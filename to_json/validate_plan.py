"""Check that a plan file follows the contract.  Usage: python validate_plan.py [action.json]"""
import json, sys
from jsonschema import validate, ValidationError

schema = json.load(open("actions.schema.json", encoding="utf-8"))
path = sys.argv[1] if len(sys.argv) > 1 else "action.json"
plan = json.load(open(path, encoding="utf-8"))
try:
    validate(plan, schema)
    print(f"OK: {len(plan['actions'])} action(s)")
except ValidationError as e:
    print("INVALID:", e.message, "| at:", list(e.path))
    sys.exit(1)
