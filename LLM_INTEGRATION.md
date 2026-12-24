# Microduck — speech → text → action JSON

## Status

Integration scaffold pending the actual teammate action contract. The existing
`speech/` module and `main.py` are unchanged. This module does not implement PPO,
motor commands or a real robot action list. Do not use the fictional test schema
on a robot.

```text
Microphone / audio file -> SpeechModule (PhoWhisper) -> result["text"]
                                       -> LLM -> strict JSON -> schema validation
                                       -> stdout (one action object per line)
```

No text, malformed JSON, a mismatch with the provided contract, unsupported
commands and endpoint failures produce no action. Runtime robot-side safety
checks (current pose, collision, limits, timeout, emergency stop) are still
required before executing any validated action. Schema validation alone cannot
prove that the LLM interpreted the speech correctly.

## 1. Install

Use Python 3.12 as recommended for the audio environment. For text-only work:

```powershell
python -m pip install -r requirements-llm.txt
```

For microphone or audio files, also install `requirements.txt` and the speech
model as documented in `README.md`.

## 2. Configure

Provide the team's actual JSON Schema describing allowed action names, required
fields, parameter types and permitted bounds. A sample action JSON alone is not
a schema. Use a restrictive schema (`enum`/`const`, `required`, `minimum`,
`maximum`, `additionalProperties: false`) and test it with the controller before
enabling robot execution.

Configure an OpenAI-compatible chat/completions API. By default the endpoint is
local; no transcript is sent to an external hosted provider unless configured.
For example, once a local server and an installed model are available:

```powershell
$env:DUCK_LLM_ENDPOINT = 'http://127.0.0.1:11434/v1/chat/completions'
$env:DUCK_LLM_MODEL = '<installed model name>'
```

For a server requiring authentication, set `DUCK_LLM_API_KEY` in the environment.
Do not commit credentials. `--endpoint` and `--llm-model` also override defaults.
There is no default action schema or guessed action.

## 3. Run

```powershell
# Text mode: no Whisper or microphone required
python action_pipeline.py --schema action_schema.json --text 'Vịt ơi, đứng lên'

# Audio file (uses existing SpeechModule)
python action_pipeline.py --schema action_schema.json --file test.wav

# One spoken command
python action_pipeline.py --schema action_schema.json --once

# Continuous microphone mode: stop with Ctrl+C
python action_pipeline.py --schema action_schema.json
```

Only validated action JSON is written to stdout; diagnostics use stderr. No
action is emitted when the result is rejected. Single-use commands exit with a
nonzero code if unsuccessful. `--model`, `--lang`, `--mic`, `--no-denoise` configure
the existing speech module. This pipeline does not drive the robot itself.

## 4. Tests

```powershell
python -m unittest discover -s tests -v
```

Tests use a mocked LLM and a fictional contract to verify the speech interface,
strict JSON parsing, validation, and CLI output. They do not verify real speech
recognition, a live LLM or the robot action contract. Once the real contract is
available, add end-to-end tests for actual supported, ambiguous and rejected
commands in Vietnamese and English before merging into main.
