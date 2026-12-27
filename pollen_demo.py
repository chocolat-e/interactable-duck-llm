"""Speech/text/JSON -> DuckPlan -> Pollen MuJoCo KINEMATIC preview (no PPO)."""

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

from mujoco_controller import MujocoController


DEMO_PLAN = {'understood': True, 'reply': 'Pollen kinematic demonstration', 'actions': [
    {'type': 'look', 'yaw_deg': 20, 'pitch_deg': 10},
    {'type': 'walk', 'direction': 'forward', 'distance_m': .2},
    {'type': 'turn', 'direction': 'left', 'degrees': 90},
    {'type': 'walk', 'direction': 'forward', 'distance_m': .2},
    {'type': 'wait', 'duration_s': .5},
    {'type': 'walk', 'direction': 'backward', 'distance_m': .1},
    {'type': 'stop'},
]}


def run_plan(dispatcher, plan):
    from validate_plan import validate_plan
    validate_plan(plan)
    print(json.dumps({'plan': plan}, ensure_ascii=True), flush=True)
    ticket = dispatcher.submit(plan)
    result = ticket.result(timeout=600)
    print(json.dumps({'execution': result}), flush=True)
    return 0 if result['status'] == 'completed' else 1


def adapter_demo(controller, headless):
    """Fixed trusted sequence on existing Pollen venv; no JSON/LLM deps required."""
    print('ADAPTER ONLY: fixed commands; dispatcher and LLM are not exercised.', file=sys.stderr)
    cancel = threading.Event()
    finished = threading.Event()
    ready = threading.Event()
    status = [1]

    def run():
        try:
            if not headless:
                while not ready.wait(.05):
                    if cancel.is_set():
                        return
            for action in DEMO_PLAN['actions']:
                if cancel.is_set() or not controller.execute(action, cancel):
                    return
                print(json.dumps({'adapter_completed': action}), flush=True)
            status[0] = 0
            if not headless:
                print('Plan finished; close viewer to exit.', file=sys.stderr)
        except Exception as exc:
            print(f'Adapter demo error: {exc}', file=sys.stderr)
            cancel.set()
        finally:
            finished.set()

    if headless:
        run()
    else:
        worker = threading.Thread(target=run, daemon=True, name='adapter-only-demo')
        worker.start()
        try:
            controller.show(cancel, ready)
        finally:
            cancel.set()
            controller.stop()
            worker.join(2)
    return status[0]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--xml', default=os.getenv('POLLEN_MODEL_XML'), help='local Pollen scene_walk.xml path')
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--adapter-demo', action='store_true', help='fixed action preview, only MuJoCo installed')
    source.add_argument('--demo', action='store_true', help='offline fixed action sequence, no LLM')
    source.add_argument('--plan', help='read one DuckPlan JSON file, no LLM')
    source.add_argument('--stdin', action='store_true', help='consume DuckPlan JSONL from stdin')
    source.add_argument('--text', help='one command via live Ollama')
    source.add_argument('--interactive', action='store_true', help='type commands via live Ollama')
    source.add_argument('--mic', action='store_true', help='continuous live Whisper + Ollama')
    source.add_argument('--file', help='transcribe one audio file then use live Ollama')
    p.add_argument('--headless', action='store_true', help='run without viewer, for automated tests')
    p.add_argument('--time-scale', type=float, default=1., help='animation speed multiplier; 0 only for headless tests')
    p.add_argument('--wake-word', action='store_true')
    p.add_argument('--llm-model', default=os.getenv('DUCK_LLM_MODEL', 'qwen2.5:3b'))
    p.add_argument('--ollama-host', default=os.getenv('OLLAMA_HOST', 'http://127.0.0.1:11434'))
    p.add_argument('--model', default='phowhisper-small', help='Whisper model')
    p.add_argument('--lang', choices=['vi', 'en', 'auto'], default='vi')
    p.add_argument('--device', type=int)
    p.add_argument('--log-file', help='optional local event JSONL')
    a = p.parse_args(argv)
    if not a.xml:
        p.error('Provide --xml pointing to Pollen scene_walk.xml, or set POLLEN_MODEL_XML')
    if a.time_scale == 0 and not a.headless:
        p.error('Zero time scale is only supported in headless mode')
    print('POLLEN KINEMATIC PREVIEW: NOT PHYSICS, NO PPO, NO HARDWARE.', file=sys.stderr, flush=True)
    try:
        controller = MujocoController(a.xml, a.time_scale)
    except (ImportError, ValueError, OSError) as exc:
        p.exit(1, f'Cannot load Pollen model: {exc}\n')
    if a.adapter_demo:
        return adapter_demo(controller, a.headless)
    try:
        from dispatcher import Dispatcher
        from planner import Planner, PlannerUnavailable, no_action
        from robot_demo import CommandSession, EventSink, show_result, parse_command, normalize, STOP
        from validate_plan import strict_loads, validate_plan
    except ImportError as exc:
        p.exit(1, f'Install requirements-llm.txt for full pipeline: {exc}\n')
    sink = EventSink(a.log_file)
    prepared = None
    if a.text is not None:
        # Single text commands are planned synchronously BEFORE opening the viewer.
        # This also prevents viewer closure from discarding an in-flight LLM request.
        print('Planning command with Ollama, please wait...', file=sys.stderr, flush=True)
        started = time.monotonic()
        command = parse_command(a.text, a.wake_word)
        try:
            if command is None:
                prepared = no_action('No command or wake phrase.')
            elif normalize(command) in STOP:
                prepared = {'understood': True, 'reply': 'Stopping.', 'actions': [{'type': 'stop'}]}
            else:
                prepared = validate_plan(Planner(model=a.llm_model, host=a.ollama_host).plan(command))
        except PlannerUnavailable as exc:
            prepared = no_action(str(exc))
            sink({'event': 'planner_error', 'error': type(exc).__name__, 'detail': str(exc)})
        except (ValueError, RuntimeError) as exc:
            prepared = no_action('Planner error; no action.')
            sink({'event': 'planner_error', 'error': type(exc).__name__})
        sink({'event': 'plan_ready', 'plan': prepared, 'asr_ms': None,
              'llm_ms': round((time.monotonic()-started)*1000, 1)})
        if not prepared['understood']:
            print(json.dumps({'plan': prepared}, ensure_ascii=True), flush=True)
            return 1
        print('Plan ready; starting preview.', file=sys.stderr, flush=True)
    dispatcher = Dispatcher(controller, emit=sink)
    done = threading.Event()
    ready = threading.Event()
    finished = threading.Event()
    outcome = [0]
    session = None
    if a.interactive or a.mic or a.file:
        session = CommandSession(Planner(model=a.llm_model, host=a.ollama_host), dispatcher, a.wake_word, sink)

    def run_commands():
        try:
            if not a.headless:
                while not ready.wait(.05):
                    if done.is_set():
                        return
                if done.is_set():
                    return
            if a.demo:
                outcome[0] = run_plan(dispatcher, DEMO_PLAN)
            elif a.plan:
                outcome[0] = run_plan(dispatcher, strict_loads(Path(a.plan).read_text(encoding='utf-8-sig')))
            elif a.stdin:
                # Never block the input reader while motion runs: a later stop can preempt.
                for line in sys.stdin:
                    if done.is_set():
                        break
                    try:
                        result = strict_loads(line)
                        validate_plan(result)
                        ticket = dispatcher.submit(result)
                        ticket.add_done_callback(lambda f: print(json.dumps({'execution': f.result()}), flush=True))
                    except ValueError as exc:
                        print(f'Rejected JSON line: {exc}', file=sys.stderr)
                if not dispatcher.wait_idle(600):
                    outcome[0] = 1
            elif a.text is not None:
                outcome[0] = run_plan(dispatcher, prepared)
            elif a.interactive:
                print('Enter voice-like text commands; type quit to exit.', file=sys.stderr)
                while not done.is_set():
                    try:
                        text = input('You: ')
                    except EOFError:
                        break
                    if text.strip().casefold() == 'quit':
                        done.set()
                        break
                    session.submit(text)
            else:
                from speech import SpeechConfig, SpeechModule
                cfg = SpeechConfig(model_size=a.model, language=None if a.lang == 'auto' else a.lang, mic_device=a.device)
                print('Loading Whisper; stay quiet during microphone calibration.', file=sys.stderr)
                ear = SpeechModule(cfg, use_mic=a.mic)
                if a.file:
                    started = time.monotonic()
                    result = ear.transcribe_file(a.file)
                    outcome[0] = 0 if show_result(session.submit(result.get('text'), round((time.monotonic()-started)*1000, 1)), True) else 1
                else:
                    while not done.is_set():
                        result = ear.listen_once()
                        if result and not done.is_set():
                            session.submit(result.get('text'), round(result.get('latency_s', 0)*1000, 1))
        except Exception as exc:
            print(f'Preview error: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
            outcome[0] = 1
            dispatcher.stop()
        finally:
            finished.set()
            if a.headless or a.interactive or a.mic or outcome[0]:
                done.set()
            elif not a.stdin:
                print('Plan finished; close the viewer to exit.', file=sys.stderr, flush=True)

    worker = None
    try:
        if a.headless:
            run_commands()
        else:
            worker = threading.Thread(target=run_commands, name='preview-input', daemon=True)
            worker.start()
            controller.show(done, ready)
            if not finished.is_set() and (a.text is not None or a.demo or a.plan or a.file):
                print('Viewer closed before command finished; cancelling motion.', file=sys.stderr, flush=True)
                return 1
        return outcome[0]
    except KeyboardInterrupt:
        return 130
    finally:
        done.set()
        if session is not None:
            session.close()
        dispatcher.close()
        if worker is not None:
            worker.join(1)


if __name__ == '__main__':
    sys.exit(main())
