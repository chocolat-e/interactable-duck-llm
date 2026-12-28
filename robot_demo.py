"""Run the full command pipeline against a MOCK controller (never hardware)."""

import argparse
import json
import os
import queue
import re
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

from dispatcher import Dispatcher, MockController
from planner import MODEL, Planner, PlannerUnavailable, no_action
from validate_plan import validate_plan


ROOT = Path(__file__).resolve().parent
STOP = {'stop', 'stop now', 'dừng', 'dừng lại', 'dừng ngay', 'khẩn cấp dừng lại'}
WAKE = re.compile(r'^(?:vịt\s+ơi|vịt|hey\s+duck|duck)(?=$|[\s,.:!?])', re.IGNORECASE)


def normalize(text):
    return ' '.join(re.sub(r'[,.:!?;]+', ' ', text.casefold()).split())


def parse_command(text, require_wake=False):
    """Wake phrase is checked AFTER ASR; this is not an always-on acoustic detector."""
    if not isinstance(text, str) or not text.strip():
        return None
    text = text.strip()
    match = WAKE.match(text)
    command = text[match.end():].lstrip(' ,.:!?') if match else text
    if normalize(command) in STOP:
        return command  # always permit explicit stop, even without wake phrase
    return command if command and (match or not require_wake) else None


class EventSink:
    """Structured stderr logs; optional local JSONL, never raw speech by default."""

    def __init__(self, path=None, quiet=False):
        self.path, self.quiet = path, quiet
        self.lock = threading.Lock()

    def __call__(self, event):
        line = json.dumps({'timestamp': time.time(), **event}, ensure_ascii=True)
        with self.lock:
            if not self.quiet:
                print(line, file=sys.stderr, flush=True)
            if self.path:
                with open(self.path, 'a', encoding='utf-8') as f:
                    f.write(line + '\n')


class FixturePlanner:
    """For offline demonstrations only: exact matching against supplied example plans."""

    def __init__(self):
        self.history = []
        samples = json.loads((ROOT / 'sample_plans.json').read_text(encoding='utf-8'))
        self.samples = {normalize(s['command']): s['plan'] for s in samples}
        self.samples['đợi 10 giây'] = {'understood': True, 'reply': 'Đợi 10 giây.',
                                       'actions': [{'type': 'wait', 'duration_s': 10}]}

    def plan(self, text):
        return self.samples.get(normalize(text), no_action('Offline fixture: unknown command.'))


class CommandSession:
    """One LLM worker, separate from the microphone and motion worker."""

    def __init__(self, planner, dispatcher, require_wake=False, emit=None, max_pending=4):
        self.planner, self.dispatcher = planner, dispatcher
        self.require_wake, self.emit = require_wake, emit or (lambda e: None)
        self._jobs = queue.Queue(maxsize=max_pending)
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._run, daemon=True, name='duck-planner')
        self._worker.start()

    def _event(self, event, **kwargs):
        try:
            self.emit({'event': event, **kwargs})
        except Exception:
            pass

    def submit(self, text, asr_ms=None):
        future = Future()
        command = parse_command(text, self.require_wake)
        with self._lock:
            if self._closed.is_set() or command is None:
                future.set_result((no_action('No command or wake phrase.'), None))
                self._event('command_ignored')
                return future
            if normalize(command) in STOP:
                # Never wait for the planner to return before requesting cancellation.
                plan = {'understood': True, 'reply': 'Stopping.', 'actions': [{'type': 'stop'}]}
                ticket = self.dispatcher.submit(plan)
                self._flush()
                self._event('plan_ready', llm_ms=0, asr_ms=asr_ms, plan=plan)
                future.set_result((plan, ticket))
                return future
            try:
                self._jobs.put_nowait((command, self.dispatcher.generation(), future, asr_ms))
            except queue.Full:
                future.set_result((no_action('Planner queue full; no action.'), None))
                self._event('planner_queue_full')
        return future

    def _flush(self):
        while True:
            try:
                _, _, future, _ = self._jobs.get_nowait()
            except queue.Empty:
                return
            future.set_result((no_action('Cancelled by stop.'), None))

    def _run(self):
        last_generation = self.dispatcher.generation()
        while not self._closed.is_set():
            try:
                command, generation, future, asr_ms = self._jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            if generation != self.dispatcher.generation() or self._closed.is_set():
                future.set_result((no_action('Stale command.'), None))
                continue
            if generation != last_generation:
                self.planner.history.clear()
                last_generation = generation
            started = time.monotonic()
            try:
                plan = validate_plan(self.planner.plan(command))
            except PlannerUnavailable as exc:
                plan = no_action(str(exc))
                self._event('planner_error', error=type(exc).__name__, detail=str(exc))
            except Exception as exc:
                plan = no_action('Planner error; no action.')
                self._event('planner_error', error=type(exc).__name__)
            # Dispatcher checks token under its own lock, including a concurrent stop.
            with self._lock:
                if generation != self.dispatcher.generation() or self._closed.is_set():
                    future.set_result((no_action('Cancelled by stop.'), None))
                    self._event('stale_plan_discarded')
                    continue
                ticket = self.dispatcher.submit(plan, generation) if plan['understood'] else None
                planner_ms = round((time.monotonic()-started)*1000, 1)
                guard_only = getattr(self.planner, 'use_llm', True) is False
                self._event('plan_ready', plan=plan, asr_ms=asr_ms, planner_ms=planner_ms,
                            llm_ms=0.0 if guard_only else planner_ms,
                            planner_mode='guard_only' if guard_only else 'llm')
                future.set_result((plan, ticket))

    def close(self):
        with self._lock:
            self._closed.set()
            self.dispatcher.stop()
            self._flush()
        self._worker.join(timeout=1)


def show_result(future, wait_motion=False):
    plan, ticket = future.result(timeout=120)
    print(json.dumps({'plan': plan}, ensure_ascii=True), flush=True)
    if wait_motion and ticket:
        result = ticket.result(timeout=120)
        print(json.dumps({'execution': result}), flush=True)
        return result['status'] == 'completed'
    return plan['understood']


def offline_demo(session, controller):
    print('OFFLINE DEMO: fixture plans + timing-only mock controller; no LLM, microphone or robot.', file=sys.stderr)
    if not show_result(session.submit('đi thẳng 0.5 mét rồi quay trái'), True):
        return 1
    controller.started.clear()
    _, ticket = session.submit('đợi 10 giây').result(10)
    if not ticket or not controller.started.wait(3):
        raise RuntimeError('Mock action did not start')
    show_result(session.submit('dừng lại'), True)
    result = ticket.result(3)
    print(json.dumps({'interrupt': result}), flush=True)
    return 0 if result['status'] == 'cancelled' else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--demo', action='store_true', help='offline fixture demonstration')
    source.add_argument('--text', help='real Ollama -> mock controller')
    source.add_argument('--file', help='real ASR + Ollama -> mock controller')
    source.add_argument('--mic', action='store_true', help='continuous ASR + Ollama -> mock controller')
    source.add_argument('--interactive', action='store_true', help='type commands while mock acts')
    p.add_argument('--wake-word', action='store_true', help='require Viet oi / Duck before commands (post-ASR)')
    p.add_argument('--llm-model', default=os.getenv('DUCK_LLM_MODEL', MODEL))
    p.add_argument('--ollama-host', default=os.getenv('OLLAMA_HOST', 'http://127.0.0.1:11434'))
    p.add_argument('--model', default='phowhisper-small')
    p.add_argument('--lang', choices=['vi', 'en', 'auto'], default='vi')
    p.add_argument('--device', type=int)
    p.add_argument('--time-scale', type=float, default=0.1)
    p.add_argument('--log-file', help='optional JSONL diagnostics (includes action plans, no raw transcript)')
    a = p.parse_args(argv)
    if a.demo and a.time_scale <= 0:
        p.error('--demo requires positive --time-scale to demonstrate cancellation')
    sink = EventSink(a.log_file)
    controller = MockController(a.time_scale)
    dispatcher = Dispatcher(controller, emit=sink)
    planner = FixturePlanner() if a.demo else Planner(model=a.llm_model, host=a.ollama_host)
    session = CommandSession(planner, dispatcher, a.wake_word and not a.demo, sink)
    try:
        if a.demo:
            return offline_demo(session, controller)
        if a.text is not None:
            return 0 if show_result(session.submit(a.text), True) else 1
        if a.interactive:
            print('Text command, or quit to exit; results appear in stderr events.', file=sys.stderr)
            while True:
                try:
                    text = input('You: ')
                except EOFError:
                    return 0
                if text.strip().lower() == 'quit':
                    return 0
                session.submit(text)
        from speech import SpeechConfig, SpeechModule
        cfg = SpeechConfig(model_size=a.model, language=None if a.lang == 'auto' else a.lang, mic_device=a.device)
        print('Loading speech model; stay quiet for calibration.', file=sys.stderr)
        ear = SpeechModule(cfg, use_mic=a.mic)
        if a.file:
            started = time.monotonic()
            result = ear.transcribe_file(a.file)
            return 0 if show_result(session.submit(result.get('text'), round((time.monotonic()-started)*1000, 1)), True) else 1
        print('Listening (mock controller). Ctrl+C to stop.', file=sys.stderr)
        while True:
            result = ear.listen_once()
            if result:
                # latency_s measures transcriber only; capture/denoise excluded.
                session.submit(result.get('text'), round(result.get('latency_s', 0)*1000, 1))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f'Demo error: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    finally:
        session.close()
        dispatcher.close()


if __name__ == '__main__':
    sys.exit(main())
