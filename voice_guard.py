"""Conservative semantic guard for the five supported duck actions.

The LLM still proposes the plan. A fully understood, bounded command has a
deterministic reference; differing action lists are corrected explicitly.
Unknown/garbled commands are rejected, never guessed into movement.
"""

import json
import re
import unicodedata

from planner import Planner, no_action
from validate_plan import validate_plan, strict_loads


N = r'(\d+(?:\.\d+)?)'
METRES = r'(m|mét|met|meters?|metres?|cm|centimet(?:re|er)?s?|centimét|xăng ti mét)'
SECONDS = r'(?:s|giây|giay|seconds?)'
DEGREES = r'(?:°|độ|do|degrees?)'
NUMBERS = {'không':0, 'một':1, 'hai':2, 'ba':3, 'bốn':4, 'tư':4, 'năm':5,
           'lăm':5, 'sáu':6, 'bảy':7, 'tám':8, 'chín':9, 'one':1, 'two':2,
           'three':3, 'four':4, 'five':5, 'six':6, 'seven':7, 'eight':8,
           'nine':9, 'ten':10, 'nửa':.5, 'half':.5}


def normalize(text):
    text = unicodedata.normalize('NFC', text).casefold().strip()
    text = re.sub(r'(?<=\d),(?=\d)', '.', text)
    # Convert common spoken Vietnamese numbers such as "hai mươi lăm".
    digit = '|'.join(k for k in NUMBERS if k in ('một','hai','ba','bốn','tư','năm','lăm','sáu','bảy','tám','chín'))
    tens = re.compile(rf'\b(?:(?P<tens>{digit}) mươi|mười)(?: (?P<ones>{digit}))?\b')
    text = tens.sub(lambda m: str((NUMBERS[m['tens']] if m['tens'] else 1)*10 + NUMBERS.get(m['ones'],0)), text)
    text = re.sub(r'\b('+'|'.join(NUMBERS)+r')\b', lambda m: str(NUMBERS[m[0]]), text)
    return ' '.join(text.strip(' .!?').split())


def bound(value, low, high):
    return round(max(low, min(high, float(value))), 6)


def reference_actions(text):
    """Return ordered actions only for fully matched supported utterances."""
    text = normalize(text)
    # Split only on explicit conjunctions/punctuation, not decimal points.
    clauses = re.split(r'\s*[,;]\s*|\s+(?:và sau đó|sau đó|rồi|and then|then|và|and)\s+', text)
    actions = []
    for clause in clauses:
        clause = clause.strip(' .!?')
        # Empty separators such as "đi thẳng, rồi quay trái" are harmless.
        clause = re.sub(r'^(?:rồi|sau đó|then)\s+', '', clause)
        if not clause:
            return None
        times = 1
        repeat = re.search(r'\s+(\d+)\s*(?:lần|times?)$', clause)
        if repeat:
            times = int(repeat[1]); clause = clause[:repeat.start()]
            if not 1 <= times <= 12:
                return None
        action = parse_clause(clause)
        if action is None or (action['type'] == 'stop' and times != 1):
            return None
        actions.extend(dict(action) for _ in range(times))
        if len(actions) > 12:
            return None
    if not actions or any(a['type'] == 'stop' for a in actions[:-1]):
        return None
    return actions


def parse_clause(clause):
    for direction, pattern in (
        ('forward', r'(?:đi\s+)?thẳng|đi tới|đi lên|tiến(?: lên| tới)?|(?:walk|go) forward|forward'),
        ('backward', r'(?:đi\s+)?lùi(?: lại)?|(?:walk|go) backward(?:s)?|backward(?:s)?')):
        match = re.fullmatch(rf'(?:{pattern})(?:\s+(?:for\s+|trong\s+)?(.+))?', clause)
        if not match:
            continue
        result = {'type':'walk', 'direction':direction}
        if match[1] is None:
            result['distance_m'] = .3 if direction == 'forward' else .1
        else:
            arg = match[1]
            distance = re.fullmatch(rf'{N}\s*{METRES}', arg)
            duration = re.fullmatch(rf'{N}\s*{SECONDS}', arg)
            if distance:
                value = float(distance[1])
                if distance[2] not in ('m','mét','met','meter','meters','metre','metres'):
                    value /= 100
                if value < .05:
                    return None
                result['distance_m'] = bound(value,.05,.8 if direction == 'forward' else .2)
            elif duration:
                if float(duration[1]) < .5:
                    return None
                result['duration_s'] = bound(duration[1],.5,10 if direction == 'forward' else 6)
            else:
                return None
        return result
    if clause in ('quay 1 vòng', 'quay một vòng', 'turn a full circle'):
        return {'type':'turn','direction':'left','degrees':360}
    if clause in ('quay lại','turn around'):
        return {'type':'turn','direction':'left','degrees':180}
    turn = re.fullmatch(rf'(?:quay|rẽ|ngoặt|xoay|turn)\s+(?:sang\s+|bên\s+)?(trái|phải|left|right)(?:\s+{N}\s*{DEGREES})?',clause)
    if turn:
        if turn[2] is not None and float(turn[2]) < 5:
            return None
        return {'type':'turn','direction':'left' if turn[1] in ('trái','left') else 'right',
                'degrees':bound(turn[2] or 90,5,360)}
    look = re.fullmatch(rf'(?:nhìn|look)\s+(?:sang\s+|bên\s+)?(trái|phải|lên|xuống|thẳng|left|right|up|down|forward)(?:\s+{N}\s*{DEGREES})?',clause)
    if look:
        amount = bound(look[2] or 20,0,28)
        return {'type':'look','yaw_deg':amount if look[1] in ('trái','left') else -amount if look[1] in ('phải','right') else 0,
                'pitch_deg':amount if look[1] in ('lên','up') else -amount if look[1] in ('xuống','down') else 0}
    if clause in ('ngẩng đầu lên','ngẩng đầu','cúi đầu xuống','cúi đầu'):
        return {'type':'look','yaw_deg':0,'pitch_deg':20 if clause.startswith('ngẩng') else -20}
    wait = re.fullmatch(rf'(?:đợi|chờ|wait)(?:\s+for)?\s+{N}\s*{SECONDS}', clause)
    if wait:
        if float(wait[1]) < .5:
            return None
        return {'type':'wait','duration_s':bound(wait[1],.5,10)}
    if clause in ('dừng','dừng lại','dừng ngay','stop','stop now'):
        return {'type':'stop'}
    return None


def grounded_reply(actions, english=False):
    """Describe exactly the actual validated actions; no invented claims."""
    parts = []
    for a in actions:
        kind = a['type']
        if english:
            if kind == 'walk':
                parts.append(f"Walk {a['direction']} {a['distance_m']:g} m" if 'distance_m' in a else f"Walk {a['direction']} {a['duration_s']:g} s")
            elif kind == 'turn':
                parts.append(f"Turn {a['direction']} {a['degrees']:g} degrees")
            elif kind == 'look':
                parts.append(f"Look (yaw {a['yaw_deg']:g}°, pitch {a['pitch_deg']:g}°)")
            elif kind == 'wait':
                parts.append(f"Wait {a['duration_s']:g} s")
            else:
                parts.append('Stop')
            continue
        if kind == 'walk':
            label = 'Đi thẳng' if a['direction'] == 'forward' else 'Đi lùi'
            parts.append(f"{label} {a['distance_m']:g} m" if 'distance_m' in a else f"{label} {a['duration_s']:g} giây")
        elif kind == 'turn':
            parts.append(f"Quay {'trái' if a['direction']=='left' else 'phải'} {a['degrees']:g} độ")
        elif kind == 'look':
            parts.append(f"Nhìn (yaw {a['yaw_deg']:g}°, pitch {a['pitch_deg']:g}°)")
        elif kind == 'wait':
            parts.append(f"Đợi {a['duration_s']:g} giây")
        else:
            parts.append('Dừng lại')
    return '; '.join(parts)+'.'


class GuardedPlanner(Planner):
    """Use Qwen for recognized speech, but enforce the exact grounded semantics."""

    def __init__(self, *args, emit=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.emit = emit or (lambda e: None)

    def _event(self, event, **fields):
        try:
            self.emit({'event':event, **fields})
        except Exception:
            pass

    def plan(self, user_text):
        if not isinstance(user_text, str) or not user_text.strip() or len(user_text)>2000:
            self.history.clear()
            return no_action('Không nghe rõ. Vui lòng nói lại.')
        text = user_text.strip()
        if normalize(text) in ('again','repeat','do it again','làm lại','lặp lại'):
            previous = strict_loads(self.history[-1]['content']) if self.history else no_action()
            if previous['understood']:
                return self._remember(text, validate_plan({'understood':True,'reply':grounded_reply(previous['actions'],text.isascii()),'actions':previous['actions']}))
            return self._remember(text,no_action('Chưa có lệnh trước hợp lệ.'))
        expected = reference_actions(text)
        if expected is None:
            self._event('guard_rejected', reason='unsupported or ambiguous transcript')
            return self._remember(text,no_action('Không hiểu rõ hoặc không hỗ trợ. Hãy nói lại lệnh cụ thể.'))
        grounded = validate_plan({'understood':True,'reply':grounded_reply(expected,text.isascii()),'actions':expected})
        # Send actual text to Qwen as before. If it misses a repeat/direction/unit,
        # the guarded reference wins; connection failures still fail closed.
        result = super().plan(text)
        if result['actions'] != expected or not result['understood']:
            self._event('guard_corrected', reason='LLM actions disagree with grounded command')
        else:
            self._event('guard_verified')
        # Replace the LLM's latest history entry, including its potentially false reply.
        self.history[-1] = {'role':'assistant','content':json.dumps(grounded, ensure_ascii=False)}
        return grounded
