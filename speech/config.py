"""Cấu hình cho module nhận dạng giọng nói của Microduck."""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class SpeechConfig:
    # --- Âm thanh ---
    sample_rate: int = 16000          # Whisper cần 16 kHz mono
    block_ms: int = 30                # mỗi khối âm thanh dài 30 ms
    mic_device: Optional[int] = None  # None = micro mặc định (xem: python main.py --list-devices)

    # --- Phát hiện giọng nói (VAD theo năng lượng) ---
    calib_s: float = 1.0              # đo tiếng ồn nền bao lâu lúc khởi động
    threshold_ratio: float = 3.0      # to hơn ồn nền bao nhiêu lần thì tính là đang nói
    min_threshold: float = 0.006      # ngưỡng tối thiểu (tránh phòng quá yên tĩnh)
    preroll_ms: int = 450             # giữ lại 450 ms trước khi bắt đầu nói (không mất chữ đầu)
    silence_ms: int = 1500             # im lặng 1.5 s thì coi là nói xong
    min_speech_ms: int = 250          # tiếng ngắn hơn thế này thì bỏ (tiếng gõ, tiếng ho)
    max_record_s: float = 25.0        # câu lệnh dài tối đa 25 s

    # --- Lọc nhiễu ---
    denoise: bool = True
    denoise_strength: float = 0.5     # 0..1, càng cao lọc càng mạnh (cao quá sẽ méo tiếng)

    # --- Whisper ---
    # phowhisper-small = Whisper được VinAI dạy thêm tiếng Việt (nằm trong models/)
    # hoặc Whisper gốc: tiny / base / small / medium / large-v3-turbo / large-v3
    model_size: str = "phowhisper-small"
    device: str = "auto"              # "auto", "cpu", "cuda"
    compute_type: str = "auto"        # "auto" -> float16 trên GPU, int8 trên CPU
    language: Optional[str] = "vi"    # None = tự nhận ngôn ngữ (Việt/Anh)
    beam_size: int = 5
    # Gợi ý từ vựng cho Whisper để nghe đúng các lệnh của con vịt
    initial_prompt: str = (
        "Từ vựng điều khiển robot: vịt ơi, đi thẳng, đi lùi, rẽ trái, rẽ phải, "
        "quay lại, dừng lại, ngồi xuống, đứng lên, đứng dậy, nhìn, đợi, lặp lại, hình vuông, mét, centimet, độ, giây, lần."
    )
    # Câu "ảo giác" Whisper hay bịa ra khi chỉ có tiếng ồn
    hallucinations: List[str] = field(default_factory=lambda: [
        "subscribe", "đăng ký kênh", "cảm ơn các bạn đã theo dõi",
        "cảm ơn các bạn đã xem", "hẹn gặp lại các bạn", "ghiền mì gõ",
        "la la school", "like và share", "vietsub", "phụ đề",
    ])
    max_no_speech_prob: float = 0.6   # đoạn có xác suất "không phải tiếng nói" cao hơn thì bỏ
