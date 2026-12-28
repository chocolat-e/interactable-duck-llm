"""Cắt câu nói từ luồng âm thanh liên tục (VAD dựa trên năng lượng).

Tách riêng khỏi micro để có thể kiểm thử bằng âm thanh giả lập.
"""
from collections import deque
from typing import Optional

import numpy as np

from .config import SpeechConfig


def rms(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(block, dtype=np.float64))) + 1e-10)


class Segmenter:
    """Nhận từng khối âm thanh; trả về cả câu nói khi người dùng nói xong."""

    def __init__(self, cfg: SpeechConfig, noise_rms: float):
        self.cfg = cfg
        self.threshold = max(noise_rms * cfg.threshold_ratio, cfg.min_threshold)
        self.preroll = deque(maxlen=max(1, cfg.preroll_ms // cfg.block_ms))
        self.silence_blocks = max(1, cfg.silence_ms // cfg.block_ms)
        self.min_blocks = max(1, cfg.min_speech_ms // cfg.block_ms)
        self.max_blocks = int(cfg.max_record_s * 1000 / cfg.block_ms)
        self.truncated = False
        self.reset()

    def reset(self):
        self.speaking = False
        self.frames = []
        self.voiced = 0
        self.silent_run = 0

    def feed(self, block: np.ndarray) -> Optional[np.ndarray]:
        loud = rms(block) > self.threshold

        if not self.speaking:
            self.preroll.append(block)
            if loud:
                self.speaking = True
                self.frames = list(self.preroll)
                self.voiced = 1
                self.silent_run = 0
            return None

        self.frames.append(block)
        if loud:
            self.voiced += 1
            self.silent_run = 0
        else:
            self.silent_run += 1

        finished = self.silent_run >= self.silence_blocks or len(self.frames) >= self.max_blocks
        if not finished:
            return None

        self.truncated = self.silent_run < self.silence_blocks
        audio = np.concatenate(self.frames).astype(np.float32)
        too_short = self.voiced < self.min_blocks
        self.reset()
        self.preroll.clear()
        return None if too_short or self.truncated else audio
