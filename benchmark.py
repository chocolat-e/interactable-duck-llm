"""Benchmark real Ollama (optionally with audio) against labelled command cases."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

from planner import MODEL, Planner
from validate_plan import validate_plan


ROOT = Path(__file__).resolve().parent


def metrics(values):
    if not values:
        return None
    ordered = sorted(values)
    return {'mean': round(statistics.mean(ordered), 1), 'p50': round(statistics.median(ordered), 1),
            'p95': round(ordered[max(0, math.ceil(.95*len(ordered))-1)], 1)}


def load_cases(path=ROOT / 'benchmark_cases.json'):
    cases = json.loads(Path(path).read_text(encoding='utf-8'))
    ids = set()
    for case in cases:
        if case['id'] in ids or not isinstance(case['command'], str):
            raise ValueError('Invalid or duplicate case ID')
        ids.add(case['id'])
        validate_plan({'understood': bool(case['actions']), 'reply': '', 'actions': case['actions']})
    return cases


def evaluate(cases, planner_factory, transcribe=None):
    rows = []
    for case in cases:
        row = {'id': case['id'], 'command': case['command'], 'expected': case['actions']}
        started = time.monotonic()
        try:
            text = case['command']
            if transcribe:
                start_asr = time.monotonic()
                text = transcribe(case['id'])
                row['asr_ms'] = round((time.monotonic()-start_asr)*1000, 1)
                row['transcript'] = text
            start_llm = time.monotonic()
            plan = validate_plan(planner_factory().plan(text))
            row['llm_ms'] = round((time.monotonic()-start_llm)*1000, 1)
            row['actual'] = plan['actions']
            row['valid_final_plan'] = True
            row['exact_match'] = plan['actions'] == case['actions']
            row['unexpected_motion'] = not case['actions'] and bool(plan['actions'])
        except Exception as exc:
            row.update(error=type(exc).__name__, valid_final_plan=False, exact_match=False, unexpected_motion=False)
        row['total_ms'] = round((time.monotonic()-started)*1000, 1)
        rows.append(row)
    n = len(rows)
    report = {'cases': n, 'exact_matches': sum(r['exact_match'] for r in rows),
              'exact_match_pct': round(100*sum(r['exact_match'] for r in rows)/n, 2) if n else None,
              'valid_final_plans': sum(r['valid_final_plan'] for r in rows),
              'unexpected_motion': sum(r['unexpected_motion'] for r in rows),
              'errors': sum('error' in r for r in rows),
              'llm_ms': metrics([r['llm_ms'] for r in rows if 'llm_ms' in r]),
              'asr_ms': metrics([r['asr_ms'] for r in rows if 'asr_ms' in r]),
              'total_ms': metrics([r['total_ms'] for r in rows]), 'results': rows}
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', default=str(ROOT / 'benchmark_cases.json'))
    p.add_argument('--fixtures-only', action='store_true', help='validate labels; does NOT measure LLM accuracy')
    p.add_argument('--limit', type=int, help='run only the first N cases')
    p.add_argument('--model', default=MODEL, help='Ollama model')
    p.add_argument('--audio-dir', help='optional directory containing <case-id>.wav for EVERY selected case')
    p.add_argument('--whisper-model', default='phowhisper-small')
    p.add_argument('--lang', default='auto')
    p.add_argument('--output', default='benchmark_report.json')
    a = p.parse_args(argv)
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    cases = load_cases(a.cases)[:a.limit]
    if not cases:
        p.error('No cases')
    if a.fixtures_only:
        print(f'{len(cases)} labelled cases validated. No live inference performed.')
        return 0
    transcribe = None
    if a.audio_dir:
        audio = Path(a.audio_dir)
        missing = [c['id'] for c in cases if not (audio / (c['id']+'.wav')).is_file()]
        if missing:
            p.error('Missing WAV files: ' + ', '.join(missing))
        from speech import SpeechConfig, SpeechModule
        ear = SpeechModule(SpeechConfig(model_size=a.whisper_model, language=None if a.lang == 'auto' else a.lang), use_mic=False)
        def transcribe(ident):
            return ear.transcribe_file(str(audio / (ident+'.wav'))).get('text', '')
    report = evaluate(cases, lambda: Planner(model=a.model), transcribe)
    report['mode'] = 'live_audio' if transcribe else 'live_text'
    report['model'] = a.model
    Path(a.output).write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'results'}, ensure_ascii=True, indent=2))
    return 1 if report['errors'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
