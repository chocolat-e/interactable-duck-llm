"""Module nhận dạng giọng nói của Microduck (Người 1: Audio -> Text).

Người 2 (LLM):

    from speech import SpeechModule

    ear = SpeechModule()          # tải model + đo ồn nền một lần
    while True:
        result = ear.listen_once()
        if result and result["text"]:
            command = result["text"]   # -> đưa vào LLM
"""
from typing import Callable, Optional

from .config import SpeechConfig

__all__ = ["SpeechConfig", "SpeechModule"]


class SpeechModule:
    def __init__(self, cfg: Optional[SpeechConfig] = None, use_mic: bool = True):
        from .transcriber import Transcriber
        self.cfg = cfg or SpeechConfig()
        self.transcriber = Transcriber(self.cfg)
        self.recorder = None
        if use_mic:
            from .recorder import Recorder
            self.recorder = Recorder(self.cfg)
            self.recorder.calibrate()

    def _clean(self, audio, noise=None):
        if not self.cfg.denoise:
            return audio
        from .denoise import clean
        return clean(audio, self.cfg.sample_rate, noise, self.cfg.denoise_strength)

    def listen_once(self, timeout: Optional[float] = None,
                    on_event: Optional[Callable[..., None]] = None) -> Optional[dict]:
        """Chờ một câu nói từ micro -> {"text", "dropped", "language", "duration_s", "latency_s"}.

        on_event: xem Recorder.record_utterance; thêm sự kiện "transcribing".
        """
        audio = self.recorder.record_utterance(timeout, on_event)
        if audio is None:
            return None
        if on_event:
            on_event("transcribing")
        audio = self._clean(audio, self.recorder.noise_sample)
        return self.transcriber.transcribe(audio)

    def transcribe_file(self, path: str) -> dict:
        """Nhận dạng từ file âm thanh (wav/mp3/m4a...) - dùng để test không cần micro."""
        from faster_whisper import decode_audio
        audio = decode_audio(path, sampling_rate=self.cfg.sample_rate)
        return self.transcriber.transcribe(self._clean(audio))
