"""Chạy thử module giọng nói của Microduck.

    python main.py                    # nghe micro liên tục, in ra văn bản
    python main.py --once             # nghe một câu rồi thoát
    python main.py --file test.wav    # nhận dạng từ file
    python main.py --json             # in kết quả dạng JSON (để nối với LLM)
    python main.py --list-devices     # xem danh sách micro
"""
import argparse
import json
import sys
import time

from speech import SpeechConfig, SpeechModule


def main():
    p = argparse.ArgumentParser(description="Microduck: giọng nói -> văn bản")
    p.add_argument("--file", help="nhận dạng từ file âm thanh thay vì micro")
    p.add_argument("--once", action="store_true", help="chỉ nghe một câu")
    p.add_argument("--json", action="store_true", help="in kết quả dạng JSON")
    p.add_argument("--model", default="phowhisper-small",
                   help="phowhisper-small (mặc định) hoặc Whisper gốc: tiny/base/small/medium/large-v3-turbo")
    p.add_argument("--lang", default="vi", help="vi, en hoặc auto")
    p.add_argument("--mic", type=int, default=None, help="số thứ tự micro")
    p.add_argument("--no-denoise", action="store_true", help="tắt lọc nhiễu")
    p.add_argument("--list-devices", action="store_true")
    a = p.parse_args()

    if a.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    cfg = SpeechConfig(
        model_size=a.model,
        language=None if a.lang == "auto" else a.lang,
        mic_device=a.mic,
        denoise=not a.no_denoise,
    )

    def status(msg):
        """Ghi đè một dòng trạng thái trên stderr (không làm bẩn stdout khi dùng --json)."""
        sys.stderr.write("\r" + msg.ljust(70)[:70])
        sys.stderr.flush()

    def end_status():
        sys.stderr.write("\r" + " " * 70 + "\r")
        sys.stderr.flush()

    last_draw = [0.0]

    def on_event(name, **info):
        if name == "level":
            now = time.time()
            if now - last_draw[0] < 0.1:   # vẽ lại tối đa 10 lần/giây
                return
            last_draw[0] = now
            width = 20
            # vạch "|" là ngưỡng: vượt qua vạch thì tính là đang nói
            mark = width // 3
            fill = min(width, int(info["level"] / info["threshold"] * mark))
            bar = "".join("#" if i < fill else ("|" if i == mark else "·") for i in range(width))
            state = "🔴 đang nghe bạn nói" if info["speaking"] else "🎙  chờ bạn nói"
            status(f"{state}  [{bar}]")
        elif name == "start":
            last_draw[0] = 0.0
        elif name == "discard":
            end_status()
            print("   (tiếng quá ngắn, bỏ qua)", file=sys.stderr)
        elif name == "end":
            end_status()
            print(f"⏹  Đã thu {info['duration_s']}s âm thanh", file=sys.stderr)
        elif name == "transcribing":
            status("⏳ đang nhận dạng...")

    def show(r):
        end_status()
        if a.json:
            print(json.dumps(r, ensure_ascii=False), flush=True)
            return
        if r["text"]:
            print(f"🦆 Nghe được: \"{r['text']}\"", flush=True)
        else:
            print("🦆 Không nghe rõ chữ nào.", flush=True)
        for d in r.get("dropped", []):
            print(f"   bỏ qua \"{d['text']}\": {d['reason']}", flush=True)
        print(f"   ({r['language']}, {r['duration_s']}s âm thanh, "
              f"{r['latency_s']}s xử lý)", flush=True)
        print(f"📤 JSON gửi về: {json.dumps(r, ensure_ascii=False)}\n", flush=True)

    print(f"Đang tải Whisper '{cfg.model_size}'...", file=sys.stderr)
    if a.file:
        show(SpeechModule(cfg, use_mic=False).transcribe_file(a.file))
        return

    print("Đang đo tiếng ồn nền, giữ im lặng 1 giây...", file=sys.stderr)
    ear = SpeechModule(cfg)
    print(f"Sẵn sàng! (ngưỡng ồn {ear.recorder.noise_rms:.4f}) Hãy nói lệnh. Ctrl+C để thoát.",
          file=sys.stderr)
    try:
        while True:
            r = ear.listen_once(on_event=on_event)
            if r:
                show(r)
            if a.once:
                break
    except KeyboardInterrupt:
        end_status()
        print("Tạm biệt!", file=sys.stderr)


if __name__ == "__main__":
    main()
