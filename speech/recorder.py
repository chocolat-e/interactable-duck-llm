"""Thu âm từ micro, tự dừng khi người dùng nói xong."""
import queue
import time
from typing import Callable, Optional

import numpy as np
import sounddevice as sd

from .config import SpeechConfig
from .segmenter import Segmenter, rms


class Recorder:
    def __init__(self, cfg: SpeechConfig):
        self.cfg = cfg
        self.block = int(cfg.sample_rate * cfg.block_ms / 1000)
        self.noise_sample: Optional[np.ndarray] = None
        self.noise_rms = 0.0

    def _stream(self, q: "queue.Queue[np.ndarray]"):
        def callback(indata, frames, t, status):
            q.put(indata[:, 0].copy())

        return sd.InputStream(
            samplerate=self.cfg.sample_rate, channels=1, dtype="float32",
            blocksize=self.block, device=self.cfg.mic_device, callback=callback,
        )

    def calibrate(self):
        """Đo tiếng ồn nền. Lúc này mọi người giữ im lặng."""
        q: "queue.Queue[np.ndarray]" = queue.Queue()
        n_blocks = max(1, int(self.cfg.calib_s * 1000 / self.cfg.block_ms))
        with self._stream(q):
            blocks = [q.get() for _ in range(n_blocks)]
        self.noise_sample = np.concatenate(blocks)
        self.noise_rms = float(np.median([rms(b) for b in blocks]))
        return self.noise_rms

    def record_utterance(self, timeout: Optional[float] = None,
                         on_event: Optional[Callable[..., None]] = None) -> Optional[np.ndarray]:
        """Chờ người dùng nói, trả về đoạn âm thanh (float32, 16 kHz). None nếu hết giờ chờ.

        on_event(name, **info) nhận các sự kiện để hiển thị trạng thái:
          "level"   level=..., threshold=..., speaking=...  (mỗi khối âm thanh)
          "start"                                          (bắt đầu nghe thấy tiếng nói)
          "discard"                                        (tiếng quá ngắn, bỏ qua)
          "end"     duration_s=...                         (nói xong)
        """
        emit = on_event or (lambda *a, **k: None)
        if self.noise_sample is None:
            self.calibrate()
        seg = Segmenter(self.cfg, self.noise_rms)
        q: "queue.Queue[np.ndarray]" = queue.Queue()
        start = time.time()
        with self._stream(q):
            while True:
                if timeout is not None and not seg.speaking and time.time() - start > timeout:
                    return None
                try:
                    block = q.get(timeout=0.5)
                except queue.Empty:
                    continue
                was_speaking = seg.speaking
                audio = seg.feed(block)
                emit("level", level=rms(block), threshold=seg.threshold, speaking=seg.speaking)
                if not was_speaking and seg.speaking:
                    emit("start")
                if seg.truncated:
                    emit("truncated")
                    # Drain the rest of this utterance until silence; never send a partial command.
                    silent = 0
                    deadline = time.monotonic() + self.cfg.max_record_s
                    while silent < seg.silence_blocks and time.monotonic() < deadline:
                        try:
                            tail = q.get(timeout=0.5)
                        except queue.Empty:
                            continue
                        silent = silent + 1 if rms(tail) <= seg.threshold else 0
                    return None
                if audio is not None:
                    emit("end", duration_s=round(len(audio) / self.cfg.sample_rate, 2))
                    return audio
                if was_speaking and not seg.speaking:
                    emit("discard")
