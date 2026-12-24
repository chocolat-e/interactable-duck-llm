"""Speech -> text -> Ollama planning -> validated DuckPlan JSON."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from planner import MODEL, Planner, PlannerUnavailable, no_action
from validate_plan import validate_plan


def from_speech(planner, result):
    return validate_plan(planner.plan(result.get("text") if isinstance(result, dict) else None))


def write_plan(path, plan):
    """Atomic snapshot: never expose a partially written action JSON."""
    target = Path(path).resolve()
    fd, temp = tempfile.mkstemp(prefix=".duck-plan-", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(validate_plan(plan), f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")
        os.replace(temp, target)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--text", help="test a command without microphone or Whisper")
    source.add_argument("--file", help="transcribe an audio file")
    p.add_argument("--once", action="store_true", help="capture one microphone utterance")
    p.add_argument("--output", help="optional atomic JSON file snapshot, e.g. action.json")
    p.add_argument("--llm-model", default=os.getenv("DUCK_LLM_MODEL", MODEL))
    p.add_argument("--ollama-host", default=os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"))
    p.add_argument("--timeout", type=float, default=30.0, help="Ollama request timeout in seconds")
    p.add_argument("--model", default="phowhisper-small", help="Whisper model")
    p.add_argument("--lang", default="vi", help="vi, en or auto")
    p.add_argument("--mic", type=int, default=None)
    p.add_argument("--no-denoise", action="store_true")
    p.add_argument("--list-devices", action="store_true")
    a = p.parse_args(argv)
    if not 0 < a.timeout < float("inf"):
        p.error("--timeout must be a finite positive number")

    def emit(plan):
        validate_plan(plan)
        if a.output:
            write_plan(a.output, plan)
        # ASCII escape avoids legacy Windows pipe encoding issues; JSON remains Unicode on decode.
        print(json.dumps(plan, ensure_ascii=True, allow_nan=False), flush=True)

    # All modes share a persistent planner so follow-up commands work in microphone mode.
    planner = Planner(model=a.llm_model, host=a.ollama_host, timeout=a.timeout)

    def handle(result):
        try:
            plan = from_speech(planner, result)
            emit(plan)
            return 0
        except PlannerUnavailable as exc:
            print(str(exc), file=sys.stderr)
            emit(no_action("Ollama unavailable; no action."))
            return 1

    try:
        if a.list_devices:
            import sounddevice as sd
            print(sd.query_devices())
            return 0
        if a.text is not None:
            return handle({"text": a.text})
        # Audio dependencies are optional for text-only tests.
        from speech import SpeechConfig, SpeechModule
        cfg = SpeechConfig(model_size=a.model, language=None if a.lang == "auto" else a.lang,
                           mic_device=a.mic, denoise=not a.no_denoise)
        print("Loading Whisper; stay quiet during microphone calibration.", file=sys.stderr)
        ear = SpeechModule(cfg, use_mic=a.file is None)
        if a.file:
            return handle(ear.transcribe_file(a.file))
        print("Ready. Speak a command. Ctrl+C to exit.", file=sys.stderr)
        while True:
            result = ear.listen_once()
            if result is None and not a.once:
                continue
            status = handle(result)
            if a.once:
                return status
    except KeyboardInterrupt:
        if a.output:
            write_plan(a.output, no_action("Pipeline stopped."))
        return 130
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        print(f"Pipeline error ({type(exc).__name__}): {exc}", file=sys.stderr)
        # Invalidate a previously written snapshot when possible, never emit a stale motion.
        if a.output:
            try:
                write_plan(a.output, no_action("Pipeline error; no action."))
            except OSError:
                print("Could not invalidate output file; do not consume it.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
