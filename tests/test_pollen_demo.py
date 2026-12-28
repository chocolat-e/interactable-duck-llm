"""Viewer lifecycle tests without requiring Pollen assets, MuJoCo or Ollama."""

import contextlib
import io
import sys
import threading
import time
import types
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


def fake_speech(result):
    speech = types.ModuleType('speech')
    speech.SpeechConfig = Mock()
    speech.SpeechModule = Mock()
    speech.SpeechModule.return_value.listen_once.return_value = result
    speech.SpeechModule.return_value.transcribe_file.return_value = result
    return speech


class VoicePipelineTests(unittest.TestCase):
    @patch('pollen_demo.MujocoController')
    @patch('voice_guard.GuardedPlanner')
    def test_one_voice_command_validates_dispatches_and_reports(self, planner, controller):
        speech = fake_speech({'text': 'Vịt ơi, đi thẳng 0.2 mét', 'latency_s': .4})
        planner.return_value.plan.return_value = PLAN
        controller.return_value.execute.return_value = True
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(sys.modules, {'speech': speech}), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = pollen_demo.main(['--xml','unused.xml','--voice-once','--wake-word','--headless','--time-scale','0'])
        self.assertEqual(rc, 0)
        planner.return_value.plan.assert_called_once_with('đi thẳng 0.2 mét')
        self.assertEqual(controller.return_value.execute.call_args.args[0], PLAN['actions'][0])
        self.assertTrue(speech.SpeechModule.call_args.kwargs['use_mic'])
        self.assertEqual(speech.SpeechConfig.call_args.kwargs['model_size'], 'phowhisper-small')
        self.assertEqual(speech.SpeechConfig.call_args.kwargs['silence_ms'], 1500)
        self.assertEqual(speech.SpeechConfig.call_args.kwargs['max_record_s'], 25)
        self.assertEqual(speech.SpeechModule.return_value.listen_once.call_args.kwargs['timeout'], 20.)
        self.assertIn('Heard: Vịt ơi', err.getvalue())
        self.assertIn('"asr_ms": 400.0', err.getvalue())
        self.assertIn('"status": "completed"', out.getvalue())

    @patch('pollen_demo.MujocoController')
    @patch('planner.Planner._chat', side_effect=AssertionError('Unexpected Ollama request'))
    def test_fast_voice_runs_guard_and_passes_beam_setting(self, chat, controller):
        speech = fake_speech({'text': 'đi thẳng', 'latency_s': .4})
        controller.return_value.execute.return_value = True
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(sys.modules, {'speech': speech}), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = pollen_demo.main(['--xml','unused.xml','--voice-once','--fast','--beam-size','1','--headless','--time-scale','0'])
        self.assertEqual(rc, 0)
        self.assertEqual(speech.SpeechConfig.call_args.kwargs['beam_size'], 1)
        self.assertIn('"planner_mode": "guard_only"', err.getvalue())
        self.assertIn('"llm_ms": 0.0', err.getvalue())
        self.assertIn('"guard_fast_path"', err.getvalue())
        controller.return_value.execute.assert_called_once()
        chat.assert_not_called()

    @patch('pollen_demo.MujocoController')
    @patch('voice_guard.GuardedPlanner')
    def test_silent_mic_never_calls_llm_or_moves(self, planner, controller):
        speech = fake_speech(None)
        out = io.StringIO()
        with patch.dict(sys.modules, {'speech': speech}), contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = pollen_demo.main(['--xml','unused.xml','--voice-once','--headless','--listen-timeout','2'])
        self.assertEqual(rc, 1)
        self.assertIn('"actions": []', out.getvalue())
        planner.assert_not_called()
        controller.return_value.show.assert_not_called()
        controller.return_value.execute.assert_not_called()

    @patch('pollen_demo.MujocoController')
    @patch('voice_guard.GuardedPlanner')
    def test_rejected_voice_still_opens_stationary_viewer(self, planner, controller):
        speech = fake_speech({'text': 'unknown command', 'latency_s': .4})
        planner.return_value.plan.return_value = {'understood':False, 'reply':'Repeat', 'actions':[]}
        with patch.dict(sys.modules, {'speech': speech}), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = pollen_demo.main(['--xml','unused.xml','--voice-once'])
        self.assertEqual(rc, 1)
        controller.return_value.show.assert_called_once()
        controller.return_value.execute.assert_not_called()

    @patch('pollen_demo.MujocoController')
    @patch('voice_guard.GuardedPlanner')
    def test_file_transcript_has_same_action_path(self, planner, controller):
        speech = fake_speech({'text': 'walk forward 0.2 meters', 'latency_s': .2})
        planner.return_value.plan.return_value = PLAN
        controller.return_value.execute.return_value = True
        with patch.dict(sys.modules, {'speech': speech}), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = pollen_demo.main(['--xml','unused.xml','--file','test.wav','--headless','--time-scale','0'])
        self.assertEqual(rc, 0)
        self.assertFalse(speech.SpeechModule.call_args.kwargs['use_mic'])
        speech.SpeechModule.return_value.transcribe_file.assert_called_once_with('test.wav')
        planner.return_value.plan.assert_called_once_with('walk forward 0.2 meters')

    @patch('pollen_demo.MujocoController')
    @patch('voice_guard.GuardedPlanner')
    def test_continuous_mic_routes_recognized_command(self, planner, controller):
        speech = fake_speech(None)
        completed = threading.Event()
        first = [{'text': 'Vịt ơi, đi thẳng', 'latency_s': .2}]
        def listen(**kwargs):
            if first:
                return first.pop()
            time.sleep(.01)
            return None
        speech.SpeechModule.return_value.listen_once.side_effect = listen
        planner.return_value.plan.return_value = PLAN
        planner.return_value.history = []
        controller.return_value.execute.side_effect = lambda *args: (completed.set(), True)[1]
        def show(done, ready):
            ready.set()
            self.assertTrue(completed.wait(2))
        controller.return_value.show.side_effect = show
        with patch.dict(sys.modules, {'speech': speech}), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = pollen_demo.main(['--xml','unused.xml','--mic','--wake-word'])
        self.assertEqual(rc, 0)
        planner.return_value.plan.assert_called_once_with('đi thẳng')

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
