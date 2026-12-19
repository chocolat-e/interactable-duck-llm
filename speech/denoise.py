"""Lọc nhiễu và chuẩn hoá âm lượng trước khi đưa vào Whisper."""
from typing import Optional

import numpy as np
import noisereduce as nr
from scipy.signal import butter, lfilter


def high_pass(audio: np.ndarray, sr: int, cutoff: float = 80.0) -> np.ndarray:
    """Bỏ tiếng ù tần số thấp (quạt, tiếng động cơ, rung bàn)."""
    b, a = butter(2, cutoff, btype="highpass", fs=sr)
    return lfilter(b, a, audio).astype(np.float32)


def normalize(audio: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = float(np.max(np.abs(audio))) if audio.size else 0.0
    return audio if m < 1e-6 else (audio * (peak / m)).astype(np.float32)


def clean(audio: np.ndarray, sr: int, noise: Optional[np.ndarray] = None,
          strength: float = 0.8) -> np.ndarray:
    audio = high_pass(audio.astype(np.float32), sr)
    audio = nr.reduce_noise(
        y=audio, sr=sr, y_noise=noise,
        stationary=noise is not None,   # có mẫu ồn nền thì dùng lọc ồn tĩnh (nhanh, ổn định)
        prop_decrease=strength,
    )
    return normalize(audio.astype(np.float32))
