import threading
import unittest

from benchmark import evaluate, load_cases, metrics
from dispatcher import Dispatcher, MockController
from robot_demo import CommandSession, FixturePlanner, parse_command
from planner import PlannerUnavailable


def plan(*actions):
    return {'understood': bool(actions), 'reply': '', 'actions': list(actions)}


WAIT = {'type': 'wait', 'duration_s': 10}
STOP = {'type': 'stop'}
TURN = {'type': 'turn', 'direction': 'left', 'degrees': 90}


class DispatcherTests(unittest.TestCase):
    def setUp(self):
        self.controller = MockController(.1)
        self.dispatcher = Dispatcher(self.controller, max_pending=1)
        self.addCleanup(self.dispatcher.close)

    def test_order_and_completion(self):
        ticket = self.dispatcher.submit(plan(TURN, STOP))
        self.assertEqual(ticket.result(3)['completed_actions'], 2)
        self.assertEqual(self.controller.events[:3], [('started', TURN), ('completed', TURN), ('stop', None)])

    def test_priority_stop_and_queue_flush(self):
        running = self.dispatcher.submit(plan(WAIT, TURN))
        self.assertTrue(self.controller.started.wait(2))
        waiting = self.dispatcher.submit(plan(TURN))
        old_generation = self.dispatcher.generation()
        overflow = self.dispatcher.submit(plan(TURN))
        self.assertEqual(overflow.result(1)['status'], 'rejected')
        stop = self.dispatcher.submit(plan(STOP))
        self.assertEqual(stop.result(1)['status'], 'completed')
        self.assertEqual(waiting.result(1)['status'], 'cancelled')
        self.assertEqual(running.result(2)['status'], 'cancelled')
        self.assertEqual(self.dispatcher.submit(plan(TURN), old_generation).result(1)['status'], 'cancelled')
        self.assertNotIn(('started', TURN), self.controller.events)

    def test_invalid_plan_never_starts(self):
        for bad in (plan({'type': 'fly'}), plan(STOP, TURN), plan()):
            self.assertEqual(self.dispatcher.submit(bad).result(1)['status'], 'rejected')
        self.assertFalse(self.controller.started.is_set())

    def test_controller_error_latches_fault(self):
        class Broken(MockController):
            def execute(self, action, cancel):
                raise RuntimeError('test fault')
        dispatcher = Dispatcher(Broken())
        self.addCleanup(dispatcher.close)
        self.assertEqual(dispatcher.submit(plan(TURN)).result(2)['status'], 'failed')
        self.assertEqual(dispatcher.submit(plan(TURN)).result(1)['status'], 'rejected')


class SessionTests(unittest.TestCase):
    def test_wake_word(self):
        self.assertIsNone(parse_command('đi thẳng', True))
        self.assertEqual(parse_command('Vịt ơi, đi thẳng', True), 'đi thẳng')
        self.assertEqual(parse_command('Hey Duck! turn left', True), 'turn left')
        self.assertEqual(parse_command('dừng lại', True), 'dừng lại')
        self.assertIsNone(parse_command('duckling walk', True))

    def test_stop_invalidates_unreturned_llm_and_pending_commands(self):
        entered, released = threading.Event(), threading.Event()
        class Slow:
            history = []
            def plan(self, text):
                entered.set()
                released.wait(3)
                return plan(TURN)
        controller = MockController(0)
        dispatcher = Dispatcher(controller)
        session = CommandSession(Slow(), dispatcher, require_wake=True)
        self.addCleanup(dispatcher.close)
        self.addCleanup(session.close)
        self.addCleanup(released.set)
        current = session.submit('vịt ơi, quay trái')
        self.assertTrue(entered.wait(1))
        queued = session.submit('vịt ơi, quay phải')
        stopping = session.submit('dừng lại')
        self.assertEqual(stopping.result(1)[1].result(1)['status'], 'completed')
        self.assertFalse(queued.result(1)[0]['understood'])
        released.set()
        self.assertFalse(current.result(2)[0]['understood'])
        self.assertFalse(controller.started.is_set())
        # Fresh post-stop instructions are allowed.
        new = session.submit('vịt ơi, quay trái').result(2)
        self.assertEqual(new[1].result(1)['status'], 'completed')

    def test_fixture_pipeline(self):
        dispatcher = Dispatcher(MockController(0))
        session = CommandSession(FixturePlanner(), dispatcher)
        self.addCleanup(dispatcher.close)
        self.addCleanup(session.close)
        planned, ticket = session.submit('đi thẳng 0.5 mét rồi quay trái').result(2)
        self.assertEqual(len(planned['actions']), 2)
        self.assertEqual(ticket.result(2)['completed_actions'], 2)


class PlannerErrorTests(unittest.TestCase):
    def test_unavailable_planner_returns_diagnostic_and_no_motion(self):
        class Unavailable:
            history = []
            def plan(self, text):
                raise PlannerUnavailable("Cannot connect to Ollama")
        controller = MockController(0)
        dispatcher = Dispatcher(controller)
        session = CommandSession(Unavailable(), dispatcher)
        self.addCleanup(dispatcher.close)
        self.addCleanup(session.close)
        result, ticket = session.submit("walk forward").result(2)
        self.assertEqual(result["actions"], [])
        self.assertIn("Cannot connect", result["reply"])
        self.assertIsNone(ticket)
        self.assertFalse(controller.started.is_set())


class BenchmarkTests(unittest.TestCase):
    def test_all_labels_valid(self):
        cases = load_cases()
        self.assertGreaterEqual(len(cases), 50)
        self.assertTrue(any(not c['actions'] for c in cases))

    def test_report_is_truthful_about_matches_and_errors(self):
        cases = [{'id':'a', 'command':'wait', 'actions':[WAIT]},
                 {'id':'b', 'command':'noise', 'actions':[]},
                 {'id':'c', 'command':'error', 'actions':[]}]
        class Fake:
            def plan(self, text):
                if text == 'error':
                    raise RuntimeError('offline')
                return plan(WAIT)
        result = evaluate(cases, Fake)
        self.assertEqual(result['exact_matches'], 1)
        self.assertEqual(result['unexpected_motion'], 1)
        self.assertEqual(result['errors'], 1)
        self.assertEqual(metrics([1, 2, 3])['p95'], 3)


if __name__ == '__main__':
    unittest.main()
