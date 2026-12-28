"""Bounded, serial action dispatcher. Controllers must cooperate with cancellation."""

import copy
import math
import threading
import time
from collections import deque
from concurrent.futures import Future
from typing import Protocol

from validate_plan import PlanError, validate_plan


class Controller(Protocol):
    def execute(self, action: dict, cancel: threading.Event) -> bool:
        """Return True on completion, False on cancellation; raise on failure."""
        ...

    def stop(self) -> None:
        """Thread-safe, non-blocking request to stop current motion."""
        ...


class MockController:
    """Timing-only simulator for demos; does not move real hardware or model pose."""

    def __init__(self, time_scale=0.1):
        if not math.isfinite(time_scale) or time_scale < 0:
            raise ValueError("time_scale must be finite and nonnegative")
        self.time_scale = time_scale
        self.started = threading.Event()
        self.events = []
        self._lock = threading.Lock()

    def _record(self, status, action=None):
        with self._lock:
            self.events.append((status, copy.deepcopy(action)))

    def execute(self, action, cancel):
        if cancel.is_set():
            return False
        kind = action['type']
        if kind == 'walk':
            duration = action.get('duration_s', action.get('distance_m', 0) / (0.09 if action['direction'] == 'forward' else 0.05))
        elif kind == 'turn':
            duration = action['degrees'] / 45
        elif kind == 'wait':
            duration = action['duration_s']
        elif kind in ('sit', 'stand'):
            duration = 1.2
        else:
            duration = 0.5
        self._record('started', action)
        self.started.set()
        interrupted = cancel.wait(duration * self.time_scale)
        self._record('cancelled' if interrupted else 'completed', action)
        return not interrupted

    def stop(self):
        self._record('stop')


class Dispatcher:
    """One worker, bounded queue, generation tokens to reject stale LLM results."""

    def __init__(self, controller: Controller, max_pending=4, emit=None):
        if max_pending < 1:
            raise ValueError("max_pending must be positive")
        self.controller = controller
        self.max_pending = max_pending
        self.emit = emit or (lambda event: None)
        self._cv = threading.Condition(threading.RLock())
        self._queue = deque()
        self._active = None
        self._epoch = 0
        self._next_id = 0
        self._closed = False
        self._fault = False
        self._worker = threading.Thread(target=self._run, name='duck-dispatcher', daemon=True)
        self._worker.start()

    def generation(self):
        with self._cv:
            return self._epoch

    def _event(self, event, **data):
        try:
            self.emit({'event': event, **data})
        except Exception:
            # Observability must never block cancellation or change motion state.
            pass

    @staticmethod
    def _finish(ticket, status, completed=0, reason=None):
        if not ticket.done():
            ticket.set_result({'status': status, 'completed_actions': completed, 'reason': reason})

    def submit(self, plan, generation=None):
        ticket = Future()
        try:
            plan = copy.deepcopy(plan)
            validate_plan(plan)
            actions = plan['actions']
            if not actions:
                self._finish(ticket, 'rejected', reason='no action')
                return ticket
            if any(a['type'] == 'stop' for a in actions[:-1]):
                raise PlanError('stop must be the final action in a compound plan')
        except (PlanError, TypeError, ValueError):
            self._finish(ticket, 'rejected', reason='invalid plan')
            return ticket
        with self._cv:
            if self._closed or self._fault:
                self._finish(ticket, 'rejected', reason='dispatcher closed or faulted')
            elif generation is not None and generation != self._epoch:
                self._finish(ticket, 'cancelled', reason='stale generation')
            elif len(actions) == 1 and actions[0]['type'] == 'stop':
                ok = self.stop()
                self._finish(ticket, 'completed' if ok else 'failed', int(ok))
            elif len(self._queue) >= self.max_pending:
                self._finish(ticket, 'rejected', reason='queue full')
            else:
                self._next_id += 1
                self._queue.append((self._next_id, actions, ticket, time.monotonic()))
                self._event('plan_queued', id=self._next_id, actions=len(actions))
                self._cv.notify_all()
        return ticket

    def stop(self):
        """Cancel active and queued motion, invalidate all outstanding generation tokens."""
        with self._cv:
            self._epoch += 1
            if self._active:
                self._active.set()
            while self._queue:
                _, _, ticket, _ = self._queue.popleft()
                self._finish(ticket, 'cancelled', reason='stop requested')
            try:
                self.controller.stop()
                success = True
            except Exception:
                self._fault = True
                success = False
            self._event('stop_requested', generation=self._epoch, success=success)
            self._cv.notify_all()
            return success

    def _run(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._queue or self._closed)
                if self._closed:
                    return
                ident, actions, ticket, queued_at = self._queue.popleft()
                cancel = self._active = threading.Event()
            started = time.monotonic()
            self._event('plan_started', id=ident, queue_ms=round((started-queued_at)*1000, 1))
            count, status, reason = 0, 'completed', None
            try:
                for action in actions:
                    if cancel.is_set():
                        status, reason = 'cancelled', 'stop requested'
                        break
                    self._event('action_started', id=ident, index=count, action=action)
                    if action['type'] == 'stop':
                        self.controller.stop()
                    elif not self.controller.execute(action, cancel):
                        status, reason = 'cancelled', 'controller cancelled'
                        break
                    if cancel.is_set():
                        status, reason = 'cancelled', 'stop requested'
                        break
                    count += 1
                    self._event('action_completed', id=ident, index=count-1)
            except Exception:
                status, reason = 'failed', 'controller failure'
                with self._cv:
                    self._fault = True
                    self.stop()
            finally:
                with self._cv:
                    if cancel.is_set() and status == 'completed':
                        status, reason = 'cancelled', 'stop requested'
                    self._active = None
                    self._finish(ticket, status, count, reason)
                    self._event('plan_finished', id=ident, status=status, completed_actions=count,
                                execution_ms=round((time.monotonic()-started)*1000, 1))
                    self._cv.notify_all()

    def wait_idle(self, timeout=None):
        with self._cv:
            return self._cv.wait_for(lambda: not self._queue and self._active is None, timeout)

    def close(self, timeout=3):
        with self._cv:
            self._closed = True
            self.stop()
            self._cv.notify_all()
        self._worker.join(timeout)
        return not self._worker.is_alive()
