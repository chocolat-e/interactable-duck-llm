# Microduck – Speech (Người 1: Audio → Text)

Nghe micro → tự phát hiện lúc bắt đầu/kết thúc nói → lọc nhiễu → Whisper → văn bản.

## Cài đặt
```bash
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```
Model mặc định là **PhoWhisper-small** (Whisper được VinAI dạy thêm tiếng Việt), đặt trong `models/phowhisper-small/`.
Nếu máy chưa có thư mục này, chuẩn bị một lần:
1. Chấp nhận điều khoản tại https://huggingface.co/vinai/PhoWhisper-small rồi đăng nhập: `hf auth login`
2. Cài công cụ chuyển đổi (chỉ cần trên laptop): `pip install torch --index-url https://download.pytorch.org/whl/cpu` rồi `pip install transformers`
3. Chuyển sang định dạng của faster-whisper:
```
ct2-transformers-converter --model vinai/PhoWhisper-small --output_dir models/phowhisper-small --quantization int8 --copy_files tokenizer.json preprocessor_config.json
```
Lên Raspberry Pi thì chỉ cần chép thư mục `models/phowhisper-small/` sang, không cần cài torch/transformers.
Muốn dùng Whisper gốc thì thêm `--model small` (tự tải lần đầu).

## Chạy thử
```bash
python main.py --list-devices     # xem micro, nếu cần chọn: --mic <số>
python main.py                    # nói lệnh, ví dụ "Vịt ơi, đi thẳng 20 cm"
python main.py --once --json      # một câu, in JSON
python main.py --file test.wav    # test bằng file ghi âm
python main.py --model small      # so sánh với Whisper gốc (base/tiny nếu máy yếu)
```
Lúc khởi động, giữ im lặng 1 giây để chương trình đo tiếng ồn nền.

## Đầu ra (giao kèo với Người 2)
```json
{"text": "vịt ơi đi thẳng ba bước", "dropped": [], "language": "vi", "duration_s": 2.1, "latency_s": 0.8}
```
`dropped`: các đoạn bị lọc bỏ, mỗi đoạn có dạng `{"text": ..., "reason": ...}`. Chỉ dùng để xem lỗi; lệnh thật nằm trong `text`.
Người 2 dùng trong code:
```python
from speech import SpeechModule
ear = SpeechModule()
result = ear.listen_once()      # chờ một câu nói
text = result["text"]           # đưa vào LLM
```

## Cấu trúc
| File | Việc |
|---|---|
| `speech/config.py` | Toàn bộ thông số (ngưỡng, model, ngôn ngữ, từ vựng gợi ý) |
| `speech/recorder.py` | Thu âm từ micro, đo ồn nền |
| `speech/segmenter.py` | Cắt câu: phát hiện bắt đầu/kết thúc nói |
| `speech/denoise.py` | Lọc ù tần số thấp + khử nhiễu + chuẩn hoá âm lượng |
| `speech/transcriber.py` | faster-whisper, lọc câu "ảo giác" |
| `main.py` | Chạy thử bằng dòng lệnh |

## Chỉnh khi gặp lỗi
- **Không bắt được tiếng / bắt cả tiếng ồn:** chỉnh `threshold_ratio` trong `config.py` (tăng nếu nhạy quá, giảm nếu không nghe thấy).
- **Bị cắt giữa câu:** tăng `silence_ms` (mặc định mới 1500, ví dụ 2000).
- **Nhận sai chữ:** thử `--model large-v3-turbo` (chậm hơn), hoặc thêm từ lệnh vào `initial_prompt`.
- **Chậm:** dùng `--model base`; có GPU NVIDIA thì tự chạy CUDA.
- **Tiếng bị méo sau khi lọc:** giảm `denoise_strength` hoặc dùng `--no-denoise`.

## Việc còn lại của Người 1
1. Thu khoảng 20 câu lệnh mẫu (`.wav`) bằng giọng các thành viên, cả lúc phòng yên tĩnh và lúc ồn.
2. Chạy `--file` trên từng câu, ghi lại tỉ lệ đúng và thời gian xử lý để đưa vào báo cáo.
3. Thống nhất với Người 2 danh sách lệnh, rồi cập nhật `initial_prompt`.


## Tích hợp LLM / Action JSON

Xem [LLM_INTEGRATION.md](LLM_INTEGRATION.md) để chạy pipeline Speech -> Text -> Ollama -> DuckPlan JSON.
