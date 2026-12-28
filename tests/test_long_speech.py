import unittest
try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("Install speech requirements to test VAD")

from speech.config import SpeechConfig
from speech.segmenter import Segmenter


class LongSpeechTests(unittest.TestCase):
    def test_pause_between_clauses_is_retained(self):
        cfg = SpeechConfig()
        seg = Segmenter(cfg, 0.001)
        n = int(cfg.sample_rate * cfg.block_ms / 1000)
        loud, quiet = np.full(n, .03), np.zeros(n)
        for i in range(4):
            for _ in range(20):
                self.assertIsNone(seg.feed(loud))
            for _ in range(30):  # 0.9 s: old cutoff would split the command
                self.assertIsNone(seg.feed(quiet))
        output = None
        for _ in range(seg.silence_blocks):
            output = seg.feed(quiet)
            if output is not None:
                break
        self.assertIsNotNone(output)
        self.assertFalse(seg.truncated)

    def test_recording_limit_rejects_prefix(self):
        cfg = SpeechConfig(max_record_s=1.0)
        seg = Segmenter(cfg, .001)
        loud = np.full(480, .03)
        for _ in range(seg.max_blocks):
            self.assertIsNone(seg.feed(loud))
        self.assertTrue(seg.truncated)

    def test_dropped_asr_segment_cancels_entire_command(self):
        from pollen_demo import report_transcript
        self.assertIsNone(report_transcript({'text':'đi thẳng', 'dropped':[{'text':'rẽ phải'}]}))
