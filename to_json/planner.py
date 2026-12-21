import json
from typing import Literal, Optional
import ollama
from pydantic import BaseModel, ValidationError

MODEL = "qwen2.5:3b"
MAX_HISTORY = 6  # recent messages kept as context

SYSTEM_PROMPT = """You are the action planner for a small walking robot duck in a simulator.
The user speaks Vietnamese or English. The text comes from speech recognition,
so it may contain mistakes; guess the most likely intended command.
Convert the command into a JSON plan.

Available actions (use ONLY these). Actions run one after another, never at the same time:
- walk: direction "forward"|"backward", and EITHER distance_m OR duration_s.
  forward: distance_m 0.05-0.8 or duration_s 0.5-10.
  backward: distance_m 0.05-0.2 or duration_s 0.5-6.
  The duck is slow (about 0.09 m/s forward, slower backward).
- turn: direction "left"|"right", degrees (5-360)
- look: yaw_deg (-28..28, positive = left), pitch_deg (-28..28, positive = up).
  The head stays there until the next look. The duck re-centres its head
  automatically before walking or turning.
- wait: duration_s (0.5-10)
- stop: no parameters

Rules:
- If no number is given: walk forward 0.3 meters, turn 90 degrees, look 20 degrees.
- Split compound commands into several actions, in order.
- "again" / "làm lại" / "lặp lại" repeats the actions of your previous plan.
- If the command is unclear or the robot cannot do it, set understood=false,
  actions=[] and explain briefly in reply.
- Write reply in the same language as the user.
- Output JSON only."""

# ---------- 1. Schema the LLM must follow ----------
class Action(BaseModel):
    type: Literal["walk", "turn", "look", "wait", "stop"]
    direction: Optional[Literal["forward", "backward", "left", "right"]] = None
    distance_m: Optional[float] = None
    duration_s: Optional[float] = None
    degrees: Optional[float] = None
    yaw_deg: Optional[float] = None
    pitch_deg: Optional[float] = None

class Plan(BaseModel):
    understood: bool
    reply: str
    actions: list[Action]

# ---------- 2. Our own validation (never trust the LLM blindly) ----------
def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def clean_action(a: Action) -> dict:
    if a.type == "walk":
        if a.direction not in ("forward", "backward"):
            raise ValueError("walk needs direction forward/backward")
        fwd = a.direction == "forward"
        max_d, max_t = (0.8, 10) if fwd else (0.2, 6)
        if a.distance_m is not None:
            return {"type": "walk", "direction": a.direction,
                    "distance_m": round(clamp(a.distance_m, 0.05, max_d), 2)}
        if a.duration_s is not None:
            return {"type": "walk", "direction": a.direction,
                    "duration_s": round(clamp(a.duration_s, 0.5, max_t), 1)}
        raise ValueError("walk needs distance_m or duration_s")
    if a.type == "turn":
        if a.direction not in ("left", "right") or a.degrees is None:
            raise ValueError("turn needs direction left/right and degrees")
        return {"type": "turn", "direction": a.direction,
                "degrees": round(clamp(a.degrees, 5, 360), 1)}
    if a.type == "look":
        return {"type": "look",
                "yaw_deg": round(clamp(a.yaw_deg or 0, -28, 28), 1),
                "pitch_deg": round(clamp(a.pitch_deg or 0, -28, 28), 1)}
    if a.type == "wait":
        if a.duration_s is None:
            raise ValueError("wait needs duration_s")
        return {"type": "wait", "duration_s": round(clamp(a.duration_s, 0.5, 10), 1)}
    return {"type": "stop"}

# ---------- 3. The planner with context ----------
history = []  # past (user, plan) messages = the "context"

def plan(user_text: str) -> dict:
    messages = ([{"role": "system", "content": SYSTEM_PROMPT}]
                + history[-MAX_HISTORY:]
                + [{"role": "user", "content": user_text}])

    for attempt in range(3):  # retry if the output is invalid
        resp = ollama.chat(model=MODEL, messages=messages,
                           format=Plan.model_json_schema(),
                           options={"temperature": 0})
        raw = resp["message"]["content"]
        try:
            p = Plan.model_validate_json(raw)
            result = {"understood": p.understood, "reply": p.reply,
                      "actions": [clean_action(a) for a in p.actions][:12]}
            if not result["understood"]:
                result["actions"] = []
            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant",
                            "content": json.dumps(result, ensure_ascii=False)})
            return result
        except (ValidationError, ValueError) as e:
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user",
                          "content": f"Invalid: {e}. Return corrected JSON only."}]

    return {"understood": False, "reply": "Sorry, I couldn't plan that.", "actions": []}

# ---------- 4. Try it in the terminal ----------
if __name__ == "__main__":
    while True:
        text = input("You: ").strip()
        if text in ("", "quit"):
            break
        result = plan(text)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        with open("action.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        with open("plans_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"command": text, "plan": result}, ensure_ascii=False) + "\n")