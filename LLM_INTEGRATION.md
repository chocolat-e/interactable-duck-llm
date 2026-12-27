# Microduck: Speech -> Text -> DuckPlan JSON

## Setup (Windows / Python 3.12 recommended)

Install the team's existing speech dependencies and the planner dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-llm.txt
ollama pull qwen2.5:3b
```

Install Ollama first and ensure its local server is running (e.g. `ollama serve`
if not already running). The default is `http://127.0.0.1:11434`; no API key is
required for local Ollama. The model can be overridden with `--llm-model` or
`DUCK_LLM_MODEL`, and host with `--ollama-host` or `OLLAMA_HOST`. Text-only mode
requires only `requirements-llm.txt`. For PhoWhisper preparation and audio device
troubleshooting see the existing `README.md`.

## Run

```powershell
# First test the planner without the microphone
python action_pipeline.py --text 'đi thẳng 0.5 mét rồi quay trái'

# File mode
python action_pipeline.py --file test.wav --output action.json

# Microphone (one utterance)
python action_pipeline.py --once --output action.json

# Microphone (persistent conversation, Ctrl+C to exit)
python action_pipeline.py

# Audio-only CLI remains unchanged
python main.py --once --json

# Optional manual planner-only REPL
python planner.py
```

Every successful call produces one DuckPlan JSON object on stdout (newline-delimited
in continuous microphone mode). Logs go to stderr. `reply` is text for the UI;
`actions` is the ordered controller input. The controller must ignore plans with
`understood: false` or empty actions. Example:

```json
{"understood":true,"reply":"Đi thẳng 0.5 mét.","actions":[{"type":"walk","direction":"forward","distance_m":0.5}]}
```

The original teammate contract is `actions.schema.json`, and `sample_plans.json`
contains the teammate's test commands. Supported actions: `walk`, `turn`, `look`,
`wait`, `stop`. No standing/sitting/PPO actions are added because they are not in
the contract. The validator additionally enforces backward limits, exactly one
walk magnitude, and consistency of `understood` with `actions`. Invalid outputs
are retried up to three times; unsafe outputs are rejected, not silently clamped.
The model is instructed to bound explicit out-of-range requests and explain the
result, matching the supplied examples. Exact stop and repeat commands are handled
deterministically; this is not a physical emergency-stop system.

## Controller handoff

Prefer consuming each fresh stdout line once (JSONL). `--output action.json` is
an optional atomic snapshot for manual debugging, NOT a live command queue.
Do not execute an old snapshot after restarting either process; do not execute a
file repeatedly if its contents haven't changed. Keep the PPO and physical robot
controller separate; downstream controller must check current pose, collision,
actual limits and emergency stop before movement. A JSON-valid LLM output does
not guarantee that speech was understood correctly. Test in simulation first.

## Validation and tests

```powershell
python validate_plan.py examples/action.json
python -m unittest discover -s tests -v
```

Unit tests do not require Ollama or Whisper; they mock their interfaces and confirm
actual supplied fixtures. After installing the models, manually test the commands
in `sample_plans.json` and collect real audio/LLM latency and accuracy. No generated
logs, models, credentials, or stale output file are checked into git.

## 5. Full software demo (no robot, no PPO needed)

The original `action_pipeline.py` still outputs just DuckPlan JSON. The new
`robot_demo.py` adds a separate planner worker, a bounded action dispatcher,
mock controller and timing/status events. No hardware is accessed by this demo.

```powershell
# Offline meeting demo: supplied example plan, then stop a running wait action
python robot_demo.py --demo

# Real Ollama, mock execution; no microphone required
python robot_demo.py --text 'đi thẳng 0.5 mét rồi quay trái'

# Real Ollama, asynchronous text input: type 'dừng lại' during execution
python robot_demo.py --interactive --time-scale 1

# Real ASR and Ollama, mock execution, optional post-ASR wake phrase
python robot_demo.py --mic --wake-word --log-file demo_events.jsonl

# Audio file integration
python robot_demo.py --file test.wav
```

`--demo` uses fixture lookup, NOT inference, so it can run on a machine with
only the LLM requirements installed and no model downloads. In live modes,
LLM planning and controller execution run in separate worker threads. The
optional wake phrase is a text prefix (`Vịt ơi`, `Duck`, `Hey Duck`) checked
after speech recognition; it is not acoustic wake-word detection. Exact stop
commands bypass both the wake phrase and LLM. Stop cancels active motion,
flushes pending motion and invalidates any pre-stop LLM result. Speech stop
still depends on capture/transcription latency. The physical robot MUST have
its own independent emergency stop, watchdog and safety limits.

`--time-scale` controls mock action durations (default 0.1, 1 is roughly the
nominal duration). Mock speed estimates are illustrative, not measured robot
kinematics. The dispatcher returns `completed`, `cancelled`, `rejected` or
`failed` with a completed-action count. Controller exceptions latch a fault
until the dispatcher is restarted. Stop in a compound plan must be last.
The optional event log includes action parameters/replies and timing but not
the raw transcript; keep logs local and avoid committing them.

### Handoff to the controller team

Implement the `Controller` protocol in `dispatcher.py`:

* `execute(action, cancel)` checks the cancellation event before starting and
  while moving, returns True on completion, False on cancellation, or raises
  on hardware/driver failure. The controller must enforce motion limits again.
* `stop()` must be thread-safe, non-blocking and stop motion, even when the
  worker is active. After returning, new movement must check its cancellation
  token. Never use the mock timing code to drive motors.

The interface deliberately does not import MuJoCo, serial, ONNX or PPO. It can
be connected after the real controller and policy are available. The JSON
schema remains unchanged (`walk`, `turn`, `look`, `wait`, `stop`).

## 6. Benchmark

```powershell
# Check 56 labelled cases without live models (not an accuracy measurement)
python benchmark.py --fixtures-only

# Quick real LLM smoke test, then full benchmark
python benchmark.py --limit 5
python benchmark.py --output benchmark_report.json

# Real audio + LLM: provide case001.wav ... case056.wav
python benchmark.py --audio-dir ./recordings --output benchmark_report.json
```

The benchmark uses fresh planner history for independent cases, Vietnamese and
English commands, sequential actions, numeric limits and unsupported commands.
It reports exact action-list match, valid final plans, unexpected motion on
unsupported commands, inference errors and mean/P50/P95 durations (ms).
Exact-match is intentionally strict: alternative valid plans may be scored as
different. ASR timings in the audio benchmark include file transcription;
they do not include human speaking or microphone capture. Reports may contain
transcripts, so keep them private. No live measurements are claimed until the
benchmark is actually run with the models installed.
