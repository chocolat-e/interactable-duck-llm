"""Validate the exact DuckPlan contract before sending plans to the controller."""

import argparse
import json
import math
from pathlib import Path

from jsonschema import Draft7Validator

SCHEMA_PATH = Path(__file__).with_name("actions.schema.json")
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
Draft7Validator.check_schema(SCHEMA)
VALIDATOR = Draft7Validator(SCHEMA)


class PlanError(ValueError):
    pass


def strict_loads(raw):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise PlanError("duplicate JSON key")
            obj[key] = value
        return obj

    def invalid_constant(value):
        raise PlanError("non-finite JSON number")

    try:
        return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid_constant)
    except (ValueError, TypeError) as exc:
        raise PlanError("Invalid JSON") from exc


def validate_plan(plan):
    """Return a valid plan unchanged; reject rather than silently alter motion."""
    # jsonschema accepts some non-finite Python floats, so reject them separately.
    def check_finite(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise PlanError("non-finite action parameter")
        if isinstance(value, dict):
            for item in value.values():
                check_finite(item)
        elif isinstance(value, list):
            for item in value:
                check_finite(item)

    check_finite(plan)
    errors = list(VALIDATOR.iter_errors(plan))
    if errors:
        error = errors[0]
        raise PlanError(f"DuckPlan schema violation at {list(error.path)}: {error.message}")
    actions = plan["actions"]
    if plan["understood"] != bool(actions):
        raise PlanError("understood must be true exactly when actions is nonempty")
    for action in actions:
        if action["type"] != "walk":
            continue
        if ("distance_m" in action) == ("duration_s" in action):
            raise PlanError("walk must use exactly one of distance_m and duration_s")
        if action["direction"] == "backward":
            if action.get("distance_m", 0) > 0.2 or action.get("duration_s", 0) > 6:
                raise PlanError("backward walk exceeds 0.2 m or 6 s")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="examples/action.json")
    args = parser.parse_args()
    try:
        plan = validate_plan(strict_loads(Path(args.path).read_text(encoding="utf-8-sig")))
    except (OSError, PlanError) as exc:
        parser.exit(1, f"INVALID: {exc}\n")
    print(f"OK: {len(plan['actions'])} action(s)")


if __name__ == "__main__":
    main()
