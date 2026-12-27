"""Viewer lifecycle tests without requiring Pollen assets, MuJoCo or Ollama."""

import contextlib
import io
import threading
import time
import unittest
from unittest.mock import Mock, patch

import pollen_demo
from planner import PlannerUnavailable


PLAN = {'understood': True, 'reply': 'Walk.', 'actions': [
    {'type': 'walk', 'direction': 'forward', 'distance_m': .2}
]}


class ViewerLifecycleTests(unittest.TestCase):
    @patch('pollen_demo.MujocoController')
    @patch('planner.Planner')
    def test_text_planned_before_viewer_and_motion_waits_for_ready(self, planner, controller):
        events = []
        executed = threading.Event()
        planner.return_value.plan.side_effect = lambda _: (events.append('planned'), PLAN)[1]
        robot = controller.return_value

        def execute(action, cancel):
            events.append('executed')
            executed.set()
            return True

        def show(done, ready):
            self.assertEqual(events, ['planned'])
            events.append('viewer_ready')
            ready.set()
            self.assertTrue(executed.wait(2))
            # Let run_commands finish before simulating the user closing the viewer.
            time.sleep(.05)

        robot.execute.side_effect = execute
        robot.show.side_effect = show
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = pollen_demo.main(['--xml', 'unused.xml', '--text', 'walk'])
        self.assertEqual(code, 0)
        self.assertEqual(events, ['planned', 'viewer_ready', 'executed'])
        self.assertIn('"status": "completed"', out.getvalue())

    @patch('pollen_demo.MujocoController')
    @patch('planner.Planner')
    def test_planner_failure_does_not_open_viewer(self, planner, controller):
        planner.return_value.plan.side_effect = PlannerUnavailable('Cannot connect to Ollama')
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = pollen_demo.main(['--xml', 'unused.xml', '--text', 'walk'])
        self.assertEqual(code, 1)
        controller.return_value.show.assert_not_called()
        controller.return_value.execute.assert_not_called()
        self.assertIn('Cannot connect to Ollama', out.getvalue())

    @patch('pollen_demo.MujocoController')
    @patch('planner.Planner')
    def test_viewer_closing_before_ready_does_not_execute(self, planner, controller):
        planner.return_value.plan.return_value = PLAN
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = pollen_demo.main(['--xml', 'unused.xml', '--text', 'walk'])
        self.assertEqual(code, 1)
        controller.return_value.execute.assert_not_called()


if __name__ == '__main__':
    unittest.main()
