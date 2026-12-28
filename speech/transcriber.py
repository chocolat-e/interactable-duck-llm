"""Chuyển âm thanh thành văn bản bằng faster-whisper."""
import time
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

from .config import SpeechConfig


def _pick_device(cfg: SpeechConfig):
    device = cfg.device
    if device == "auto":
        try:
            import ctranslate2
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            device = "cpu"
    compute = cfg.compute_type
    if compute == "auto":
        compute = "float16" if device == "cuda" else "int8"
    return device, compute


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _resolve_model(name: str) -> str:
    """PhoWhisper (VinAI) nằm sẵn trong thư mục models/ sau khi chuyển đổi;
    các tên Whisper gốc (small, medium...) thì faster-whisper tự tải."""
    if not name.lower().startswith("phowhisper"):
        return name
    path = MODELS_DIR / name.lower()
    if not (path / "model.bin").exists():
        size = name.split("-", 1)[-1]
        raise FileNotFoundError(
            f"Chưa có model '{name}' trong {path}.\n"
            f"Cần chấp nhận điều khoản tại https://huggingface.co/vinai/PhoWhisper-{size}, "
            f"đăng nhập (hf auth login) rồi chạy:\n"
            f"  ct2-transformers-converter --model vinai/PhoWhisper-{size} "
            f"--output_dir models/{name.lower()} --quantization int8 "
            f"--copy_files tokenizer.json preprocessor_config.json"
        )
    return str(path)


class Transcriber:
    def __init__(self, cfg: SpeechConfig):
        self.cfg = cfg
        device, compute = _pick_device(cfg)
        self.device = device
        # Whisper gốc: lần đầu chạy sẽ tự tải model. PhoWhisper: đọc từ thư mục models/
        self.model = WhisperModel(_resolve_model(cfg.model_size),
                                  device=device, compute_type=compute)

    def _is_hallucination(self, text: str) -> bool:
        low = text.lower()
        return any(h in low for h in self.cfg.hallucinations)

    def transcribe(self, audio: np.ndarray) -> dict:
        t0 = time.time()
        segments, info = self.model.transcribe(
            audio.astype(np.float32),
            language=self.cfg.language,
            beam_size=self.cfg.beam_size,
            initial_prompt=self.cfg.initial_prompt if self.cfg.language == "vi" else None,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 1000, "speech_pad_ms": 400},
            condition_on_previous_text=False,  # giảm lặp chữ / bịa chữ
        )
        parts, dropped = [], []
        for s in segments:
            t = s.text.strip()
            if not t:
                continue
            if s.no_speech_prob > self.cfg.max_no_speech_prob:
                dropped.append({"text": t, "reason": f"có vẻ không phải tiếng nói "
                                                     f"({s.no_speech_prob:.0%})"})
            elif self._is_hallucination(t):
                dropped.append({"text": t, "reason": "câu Whisper hay bịa khi có tiếng ồn"})
            else:
                parts.append(t)
        text = " ".join(parts).strip()
        return {
            "text": text,
            "dropped": dropped,
            "language": info.language,
            "duration_s": round(len(audio) / self.cfg.sample_rate, 2),
            "latency_s": round(time.time() - t0, 2),
        }
