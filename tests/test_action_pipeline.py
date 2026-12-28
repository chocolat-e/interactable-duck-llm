import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from action_pipeline import from_speech, main, write_plan
from planner import Planner, PlannerUnavailable
from validate_plan import PlanError, SCHEMA, strict_loads, validate_plan


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = json.loads((ROOT / "sample_plans.json").read_text(encoding="utf-8"))


def response(plan):
    return {"message": {"content": json.dumps(plan, ensure_ascii=False)}}


class ContractTests(unittest.TestCase):
    def test_supplied_examples(self):
        self.assertEqual(len(SAMPLES), 11)
        for item in SAMPLES:
            with self.subTest(command=item["command"]):
                self.assertEqual(validate_plan(item["plan"]), item["plan"])
        validate_plan(strict_loads((ROOT / "examples/action.json").read_text(encoding="utf-8")))

    def test_bad_actions(self):
        invalid = [
            {"type": "stand", "extra": 1}, {"type": "sit", "duration_s": 1}, {"type": "walk", "direction": "left", "distance_m": .3},
            {"type": "walk", "direction": "backward", "distance_m": .3},
            {"type": "walk", "direction": "backward", "duration_s": 7},
            {"type": "walk", "direction": "forward", "distance_m": .5, "duration_s": 4},
            {"type": "walk", "direction": "forward", "distance_m": 2},
            {"type": "look", "yaw_deg": 29, "pitch_deg": 0},
            {"type": "turn", "direction": "left", "degrees": float("inf")},
            {"type": "stop", "extra": 1},
        ]
        for action in invalid:
            with self.subTest(action=action), self.assertRaises(PlanError):
                validate_plan({"understood": True, "reply": "test", "actions": [action]})

    def test_posture_json_contract(self):
        plan = {"understood": True, "reply": "sit and stand", "actions": [{"type": "sit"}, {"type": "stand"}]}
        self.assertEqual(validate_plan(plan), plan)
        chat = Mock(return_value=response(plan))
        self.assertEqual(Planner(chat=chat).plan("ngồi xuống rồi đứng lên"), plan)

    def test_consistency_and_count(self):
        for understood, actions in [(False, [{"type": "stop"}]), (True, []), (True, [{"type": "stop"}] * 13)]:
            with self.assertRaises(PlanError):
                validate_plan({"understood": understood, "reply": "test", "actions": actions})

    def test_strict_json(self):
        for raw in ('{"a":1,"a":2}', '{"a":NaN}', '```json\n{}\n```'):
            with self.assertRaises(PlanError):
                strict_loads(raw)


class PlannerTests(unittest.TestCase):
    def test_supplied_plans_pass_through_mock_llm(self):
        for sample in SAMPLES:
            with self.subTest(command=sample['command']):
                chat = Mock(return_value=response(sample['plan']))
                planner = Planner(chat=chat)
                self.assertEqual(planner.plan(sample['command']), sample['plan'])
                if chat.called:
                    self.assertEqual(chat.call_args.kwargs['format'], SCHEMA)
                    self.assertEqual(chat.call_args.kwargs['messages'][-1]['content'], sample['command'])

    def test_retry_invalid_then_valid(self):
        chat = Mock(side_effect=[response({"understood": True, "reply": "bad", "actions": [{"type": "walk", "direction": "backward", "distance_m": 1}]}), response(SAMPLES[2]['plan'])])
        self.assertEqual(Planner(chat=chat).plan("lùi lại"), SAMPLES[2]['plan'])
        self.assertEqual(chat.call_count, 2)

    def test_three_invalid_outputs_fail_closed(self):
        chat = Mock(return_value={"message": {"content": "not JSON"}})
        result = Planner(chat=chat).plan("test")
        self.assertFalse(result['understood'])
        self.assertEqual(result['actions'], [])
        self.assertEqual(chat.call_count, 3)

    def test_stop_bypasses_unavailable_model(self):
        chat = Mock(side_effect=OSError())
        self.assertEqual(Planner(chat=chat).plan("Vịt ơi, dừng lại!")["actions"], [{"type": "stop"}])
        chat.assert_not_called()

    def test_repeat_and_reject_invalid_previous(self):
        chat = Mock(side_effect=[response(SAMPLES[0]['plan']), response(SAMPLES[-1]['plan'])])
        planner = Planner(chat=chat)
        self.assertFalse(planner.plan("again")['understood'])
        original = planner.plan(SAMPLES[0]['command'])
        self.assertEqual(planner.plan("lặp lại")['actions'], original['actions'])
        planner.plan(SAMPLES[-1]['command'])
        self.assertEqual(planner.plan("again")['actions'], [])

    def test_empty_speech_skips_model(self):
        chat = Mock()
        planner = Planner(chat=chat)
        for result in (None, {}, {"text": "", "dropped": [{"text": "noise"}]}):
            self.assertFalse(from_speech(planner, result)['understood'])
        chat.assert_not_called()

    def test_connection_error_clears_context(self):
        chat = Mock(side_effect=[response(SAMPLES[0]['plan']), OSError()])
        planner = Planner(chat=chat)
        planner.plan("walk then turn")
        with self.assertRaises(PlannerUnavailable):
            planner.plan("walk")
        self.assertFalse(planner.plan("again")['understood'])


class PipelineTests(unittest.TestCase):
    @patch("action_pipeline.Planner")
    def test_text_cli_stdout_and_snapshot(self, planner):
        planner.return_value = Planner(chat=Mock(return_value=response(SAMPLES[0]['plan'])))
        with tempfile.TemporaryDirectory() as tmp:
            out, path = io.StringIO(), Path(tmp) / "action.json"
            with contextlib.redirect_stdout(out):
                code = main(["--text", SAMPLES[0]['command'], "--output", str(path)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out.getvalue()), SAMPLES[0]['plan'])
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), SAMPLES[0]['plan'])

    @patch("action_pipeline.Planner")
    def test_speech_file_path_and_mic(self, planner):
        planner.return_value = Planner(chat=Mock(return_value=response(SAMPLES[0]['plan'])))
        fake = types.ModuleType("speech")
        fake.SpeechConfig = Mock()
        fake.SpeechModule = Mock()
        transcript = {"text": SAMPLES[0]['command'], "dropped": [], "language": "vi"}
        fake.SpeechModule.return_value.transcribe_file.return_value = transcript
        fake.SpeechModule.return_value.listen_once.return_value = transcript
        for args, use_mic in [(["--file", "test.wav"], False), (["--once"], True)]:
            out = io.StringIO()
            with patch.dict(sys.modules, {"speech": fake}), contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(args), 0)
            self.assertEqual(json.loads(out.getvalue()), SAMPLES[0]['plan'])
            self.assertEqual(fake.SpeechModule.call_args.kwargs['use_mic'], use_mic)

    @patch("action_pipeline.Planner")
    def test_outage_replaces_old_snapshot(self, planner):
        planner.return_value = Planner(chat=Mock(side_effect=OSError()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "action.json"
            write_plan(path, SAMPLES[0]['plan'])
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["--text", "walk", "--output", str(path)]), 1)
            self.assertEqual(json.loads(out.getvalue())['actions'], [])
            self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['actions'], [])


class PlannerDiagnosticsTests(unittest.TestCase):
    def test_connection_error_reports_local_server(self):
        chat = Mock(side_effect=ConnectionError("private endpoint"))
        with self.assertRaisesRegex(PlannerUnavailable, "Cannot connect to Ollama") as ctx:
            Planner(chat=chat).plan("walk")
        self.assertNotIn("private endpoint", str(ctx.exception))

    def test_missing_model_reports_pull(self):
        class MissingModel(Exception):
            status_code = 404
        with self.assertRaisesRegex(PlannerUnavailable, "ollama list"):
            Planner(chat=Mock(side_effect=MissingModel("private details"))).plan("walk")

    def test_timeout_reports_timeout(self):
        with self.assertRaisesRegex(PlannerUnavailable, "timed out"):
            Planner(chat=Mock(side_effect=TimeoutError())).plan("walk")


if __name__ == "__main__":
    unittest.main()
