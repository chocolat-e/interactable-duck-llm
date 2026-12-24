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
