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
`wait`, `stop`, plus the new schema extensions `sit` and `stand`. Existing
plans remain valid; downstream controllers must implement the new actions before
using them. PPO is not part of this preview. The validator additionally enforces backward limits, exactly one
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

# Real audio + LLM: provide case001.wav ... case061.wav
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

## 7. Preview on the actual Pollen MicroDuck MJCF

`mujoco_controller.py` implements the `Controller` protocol against Pollen's
local `scene_walk.xml`. It uses the `STAND` keyframe, named free joint and head
joints. The Pollen model and meshes are **not** copied into this repository.
It is a **kinematic animation** (`mj_forward`, no `mj_step`): forward/backward
translate the root along its heading, turn rotates its quaternion (including
360-degree turns), look sets head yaw/pitch with model limits, and wait/stop
hold the displayed pose. Illustrative leg swing is not a walking gait. There
are no contact, balance, torque, collision or policy performance guarantees.

### Run immediately with an existing Pollen virtual environment (Windows)

From the `tma` checkout of this repository in PowerShell, set your Pollen repo
root and its existing Python interpreter. Adjust the example root as needed.

```powershell
$pollen = 'D:\microduck_rl-develop\microduck_rl-develop'
$python = "$pollen\.venv\Scripts\python.exe"
$env:POLLEN_MODEL_XML = "$pollen\src\mjlab_microduck\robot\microduck\scene_walk.xml"

# Real MJCF animation of a fixed 7-action sequence; no LLM, no JSON dependencies
& $python pollen_demo.py --adapter-demo

# Headless smoke test (same actual MJCF, no rendering)
& $python pollen_demo.py --adapter-demo --headless --time-scale 0
```

The adapter-only demo deliberately bypasses the dispatcher and LLM. It is
useful when only the existing MuJoCo virtual environment is installed.

### Connect the complete pipeline

Install the extra dependencies in the same Python environment (or use a
separate Python 3.12 venv with MuJoCo installed). For an existing uv-created
environment without `pip`:

```powershell
uv pip install --python $python -r requirements-llm.txt
# For live microphone/audio only, also install the speech dependencies:
uv pip install --python $python -r requirements.txt

# Real model + validated dispatcher, no inference needed
& $python pollen_demo.py --demo

# Load teammate's actual action JSON file (no inference needed)
& $python pollen_demo.py --plan examples/action.json

# Direct live Ollama text command
& $python pollen_demo.py --text 'nhìn sang trái rồi đi thẳng 0.2 mét'

# Continuous live speech -> LLM -> JSON -> dispatcher -> Pollen preview
& $python pollen_demo.py --mic --wake-word

# Optional text REPL, issue stop while an action is running
& $python pollen_demo.py --interactive

# Headless actual model integration smoke test
& $python pollen_demo.py --demo --headless --time-scale 0
```

Use `--xml <path>` instead of the environment variable if preferred. In a
fresh environment, install `requirements-mujoco.txt` as well. Set up Ollama
and PhoWhisper as above for live inference. `--stdin` accepts one validated
DuckPlan per line from an external producer, never re-reading a snapshot.
`--adapter-demo` and `--demo` are distinct: the first requires only MuJoCo;
the second exercises the dispatcher using fixed actions. Close the viewer to
exit. Default time scale 1 uses illustrative nominal times.

Pollen locomotion defines forward as body **+X**, not the exported camera's
view direction. Positive yaw is left and positive pitch is up in Pollen's
`infer_policy.py` keyboard convention. Later, replace the preview with a real
MuJoCo physics/policy controller while preserving `execute(action, cancel)`
and `stop()`. The preview uses Pollen scene keyframes SIT and STAND for the
new posture actions, preserving planar position and heading.

Opt-in real-model tests (geometry, orientation, posture and cancellation):

```powershell
& $python -m unittest discover -s tests -p test_mujoco_controller.py -v
```

These tests skip if the environment variable or MuJoCo is absent. CI does not
download third-party model assets. The viewer, live ASR/LLM and real physics
still require separate validation; the headless adapter tests do not establish
locomotion accuracy or stability.

### Troubleshooting: viewer stays still after `--text`

A `PlannerUnavailable` event means the command did not reach the dispatcher:
`understood: false, actions: []` is an intentional fail-closed result. Check Ollama
in PowerShell before attempting a live demo:

```powershell
ollama --version
ollama list
Invoke-RestMethod http://127.0.0.1:11434/api/tags
# If the configured model is missing:
ollama pull qwen2.5:3b
# In a separate terminal, start the server if it is not already running:
ollama serve
# Quick English test to isolate terminal Unicode issues:
& $python pollen_demo.py --text 'walk forward 0.2 meters then turn left' --ollama-host http://127.0.0.1:11434
```

Use `--adapter-demo` without Ollama to test the model movement independently.
If Vietnamese appears as literal question marks in the terminal, retype the
command in an editor/PowerShell with UTF-8, or test in English first.

For one-shot `--text` commands, the terminal now reports `Planning command
with Ollama` before opening the viewer. A validated plan must be ready first;
the motion worker starts only after the viewer's initial frame has synced.
If the viewer closes early, the preview cancels and returns a failure status.
Once a plan finishes successfully, the viewer stays open until you close it.

### Voice-to-action demo

`pollen_demo.py` now provides one-shot microphone input and continuous voice
input using the same DuckPlan contract, validator and controller. For Vietnamese it now defaults to local `phowhisper-small` (see README for
first-time conversion); `--model small` explicitly selects stock Whisper.
English and auto language use multilingual Whisper small by default. The original `main.py` / `action_pipeline.py` defaults remain
unchanged. To put Hugging Face downloads on a larger drive (Windows):

```powershell
$env:HF_HOME = 'D:\HuggingFace'
uv pip install --python $python -r requirements.txt -r requirements-llm.txt

# Check microphone IDs if the default input device is wrong
& $python main.py --list-devices

# Speak one command when prompted. Plan is ready before the viewer opens.
& $python pollen_demo.py --voice-once --lang vi --wake-word

# Continuous command/stop processing; close viewer to exit
& $python pollen_demo.py --mic --lang vi --wake-word

# Optional specific microphone and longer one-shot timeout
& $python pollen_demo.py --voice-once --device 1 --listen-timeout 30

# Diagnose silence/noise using raw audio without denoising
& $python pollen_demo.py --voice-once --no-denoise
```

Status in the terminal shows speech detection, recognition, `Heard: ...`,
the validated DuckPlan and execution events with ASR/LLM timings. Raw
transcripts are displayed in the console only, not saved to the event log.
One-shot silence, empty ASR output or an unsupported plan never moves the
model. A rejected one-shot microphone command opens a stationary viewer
(unless headless); close it to exit or use `--mic` for continuous retries. Continuous mode uses bounded microphone waits and a separate planner
worker so an exact stop command can cancel active motion and stale LLM output
after recognition. This remains a kinematic simulation; the real microphone
and live ASR still need testing on the user's machine.

### Guarded speech semantics

Voice input (`--voice-once`, `--mic`, and `--file`) checks the transcript
against a conservative grammar of explicit Vietnamese and English motion
commands before requesting an Ollama plan. It verifies the full sequence,
directions, numeric units and repeat counts. If the Ollama actions disagree
with a recognized command, the guard substitutes the validated reference
actions and generates a reply from the actual actions. Unrecognized or
ambiguous clauses reject the entire command rather than guessing.

Events: `guard_verified` (matching plan), `guard_corrected` (reference
used), `guard_rejected` (no motion). The guard also accepts compact Vietnamese
centimetre spelling (`xăngtimét`, `xentimét`) and logs `guard_asr_corrected`
when repairing the specific homophone `dễ phải/trái` following a complete
explicit walk-distance command. Other ambiguous phrases remain rejected. The same check can be tested without
a microphone:

```powershell
& $python pollen_demo.py --text "Turn right 4 times" --guarded --headless --time-scale 0
& $python pollen_demo.py --voice-once --lang vi
```

This guard is intentionally strict: some natural paraphrases will need to
be repeated in more explicit language. It cannot recover the original
speech when Whisper produces a different but valid command. Ollama must
still be available for matched commands; its latency is not eliminated.

### Vietnamese long commands and shapes

Prepare VinAI PhoWhisper-small once (see [README](README.md)); use the existing
Pollen Python environment. For CPU, the int8 conversion is preferable.
To keep Hugging Face downloads off C: set `HF_HOME` before downloading.
The local model is read from `models/phowhisper-small/`; missing models
produce a clear setup error, not a silent fallback to stock Whisper.
`--model small` remains supported for A/B comparisons.

```powershell
$env:HF_HOME = 'D:\HuggingFace'
& $python pollen_demo.py --voice-once --lang vi
& $python pollen_demo.py --voice-once --lang vi --silence-ms 2000
& $python pollen_demo.py --voice-once --lang vi --model small
& $python pollen_demo.py --text "Walk forward 20 cm then turn right, repeat 4 times" --guarded
```

Supported speech examples:
- Vịt ơi, đi thẳng rẽ phải.
- Đi thẳng rồi rẽ phải, lặp lại bốn lần.
- Đi theo hình vuông cạnh 20 cm.
- Đi thẳng rẽ phải đi thẳng rẽ phải đi thẳng rẽ phải đi thẳng rẽ phải.

The last three generate eight ordered actions. Explicit square sides must
be 0.05–0.8 m; omitted side defaults to 0.3 m, turn right by default.
No schema changes. The 12-action limit remains.
The microphone now waits 1.5 s of silence and captures up to 25 s
(configurable); a capture that hits the limit is discarded instead of
executing a partial prefix. The longer silence window increases voice stop
recognition latency; this is a simulation preview, not a hardware emergency stop.
ASR-dropped segments also reject the entire transcript in Pollen.

### Reduce live command latency on a CPU laptop

For an explicitly opted-in demo that uses the validated command grammar
directly, bypass Ollama with `--fast`. Unsupported commands still reject;
this mode is not an LLM integration benchmark. Use `--beam-size 1` to test
faster ASR decoding at a possible accuracy cost. The default beam remains 5.
A slightly shorter pause threshold is useful for short commands, but may
split longer spoken sequences; preserve the default 1500 ms for those.

```powershell
# Fast guarded preview: no Ollama inference.
& $python pollen_demo.py --mic --lang vi --fast --beam-size 1 --silence-ms 1200

# Full ASR -> Ollama -> JSON -> action path, with quicker ASR decoding.
& $python pollen_demo.py --mic --lang vi --beam-size 1
```

For accepted self-contained guarded commands, the Ollama path now sends
only the current command and system prompt. The guard retains local plan
history for explicit repeat commands. Logs report `planner_ms`;
`planner_mode=guard_only` and `llm_ms=0` identify the fast mode.
Actual ASR and end-to-end latency must be measured on the target machine.

### Sitting and standing (Pollen demonstration)

The DuckPlan schema adds `{"type":"sit"}` and `{"type":"stand"}`, without
additional fields. Both Vietnamese and English are accepted by the guard,
in regular LLM mode and in `--fast` mode. The original sample plans remain
valid. Pollen uses the model's local SIT/STAND keyframes with 1.2-second
smooth interpolation, keeping current x/y and heading and respecting joint
limits. Walking or turning from a lowered pose first restores STAND.
A missing SIT keyframe means that model cannot demonstrate sitting.
No dynamics, balance, or hardware posture control is implemented.

```powershell
# Live stage demo (fast grammar mode)
& $python pollen_demo.py --mic --lang vi --fast --beam-size 1

# A complete preprogrammed motion demo without ASR/Ollama
& $python pollen_demo.py --demo

# Test the same sequence as a typed guarded command
& $python pollen_demo.py --text "Sit down then wait 2 seconds then stand up" --fast
```

Suggested spoken commands: "Vịt ơi, ngồi xuống rồi đợi hai giây rồi đứng lên",
followed by "Đi theo hình vuông cạnh hai mươi centimet". Issue the square
as a separate command (it is a standalone macro in the strict guard).
