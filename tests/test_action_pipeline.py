import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from action_pipeline import ActionPipeline, PipelineError, load_validator, main


# Deliberately fictional test contract, NOT the robot's real action format.
TEST_SCHEMA = {
    "type": "object",
    "properties": {
        "test_action": {"enum": ["test_move", "test_stop"]},
        "count": {"type": "integer", "minimum": 1, "maximum": 3},
    },
    "required": ["test_action", "count"],
    "additionalProperties": False,
}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "schema.json"
        self.path.write_text(json.dumps(TEST_SCHEMA), encoding="utf-8")
        schema, validator = load_validator(self.path)
        self.client = Mock()
        self.pipeline = ActionPipeline(self.client, schema, validator)

    def test_text_to_json(self):
        self.client.complete.return_value = '{"test_action":"test_move","count":2}'
        self.assertEqual(self.pipeline.from_text("đi hai bước"),
                         {"test_action": "test_move", "count": 2})
        messages = self.client.complete.call_args.args[0]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1], {"role": "user", "content": "đi hai bước"})

    def test_speech_contract(self):
        self.client.complete.return_value = '{"test_action":"test_stop","count":1}'
        result = self.pipeline.from_speech({"text": "dừng lại", "dropped": [{"text": "noise"}], "language": "vi"})
        self.assertEqual(result["test_action"], "test_stop")
        self.assertEqual(self.client.complete.call_args.args[0][1]["content"], "dừng lại")

    def test_empty_transcript_never_calls_model(self):
        for raw in (None, {}, {"text": " "}, {"text": 123}):
            with self.subTest(raw=raw), self.assertRaises(PipelineError):
                self.pipeline.from_speech(raw)
        self.client.complete.assert_not_called()

    def test_reject_invalid_outputs(self):
        invalid = ["null", "[]", "not json", "```json\n{}\n```", "{}",
                   '{"test_action":"unknown","count":1}',
                   '{"test_action":"test_move","count":999}',
                   '{"test_action":"test_move","count":1,"extra":true}',
                   '{"test_action":"test_move","count":1,"count":2}',
                   '{"test_action":"test_move","count":NaN}']
        for raw in invalid:
            with self.subTest(raw=raw), self.assertRaises(PipelineError):
                self.client.complete.return_value = raw
                self.pipeline.from_text("test")

    def test_example_is_not_schema(self):
        self.path.write_text('{"action":"walk"}', encoding="utf-8")
        with self.assertRaises(PipelineError):
            load_validator(self.path)

    def test_remote_schema_ref_rejected(self):
        self.path.write_text('{"$ref":"https://example.com/schema"}', encoding="utf-8")
        with self.assertRaises(PipelineError):
            load_validator(self.path)

    @patch("action_pipeline.ChatClient")
    def test_cli_outputs_only_action(self, client):
        client.return_value.complete.return_value = '{"test_action":"test_move","count":1}'
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(["--text", "test", "--schema", str(self.path), "--llm-model", "mock"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue()), {"test_action": "test_move", "count": 1})

    @patch("action_pipeline.ChatClient")
    def test_cli_rejects_invalid_result(self, client):
        client.return_value.complete.return_value = '{}'
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = main(["--text", "test", "--schema", str(self.path), "--llm-model", "mock"])
        self.assertEqual(rc, 1)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("No action", err.getvalue())


if __name__ == "__main__":
    unittest.main()
