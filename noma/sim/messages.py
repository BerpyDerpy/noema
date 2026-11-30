"""The sim-brain message contract. See docs/contracts/messages.md.

Messages are plain JSON-ready dictionaries. This module holds the version and the
check that an incoming action is well formed.
"""

import math

VERSION = "0.1"

# Extra fields each action needs, and may have.
ACTIONS = {
    "drive": ({"to_m"}, set()),
    "sense": ({"sensor"}, {"target"}),
    "wait": ({"duration_s"}, set()),
    "conclude": ({"target", "explanations"}, {"response", "evidence_steps"}),
    "finish": (set(), set()),
}
_ENVELOPE = {"v", "type", "action_id", "step", "do"}

TERMINATED = {"finished", "trapped"}
TRUNCATED = {"battery_out", "time_out", "step_limit", "aborted"}


def action(step: int, do: str, action_id: str | None = None, **fields) -> dict:
    """Build an action message."""
    return {"v": VERSION, "type": "action", "action_id": action_id or f"a{step + 1}", "step": step, "do": do, **fields}


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_text(value) -> bool:
    return isinstance(value, str) and bool(value)


def problem_with(message) -> str | None:
    """Why an action is malformed, or None if it is fine."""
    if not isinstance(message, dict):
        return "an action must be a JSON object"
    if message.get("v") != VERSION:
        return f"version must be {VERSION}"
    if message.get("type") != "action":
        return "type must be action"
    if not _is_text(message.get("action_id")):
        return "action_id must be text"
    step = message.get("step")
    if not isinstance(step, int) or isinstance(step, bool):
        return "step must be a whole number"
    do = message.get("do")
    if not isinstance(do, str) or do not in ACTIONS:
        return f"do must be one of {', '.join(ACTIONS)}"
    required, optional = ACTIONS[do]
    fields = set(message) - _ENVELOPE
    if required - fields:
        return f"{do} needs {', '.join(sorted(required - fields))}"
    if fields - required - optional:
        return f"{do} does not take {', '.join(sorted(map(str, fields - required - optional)))}"
    if do == "drive":
        point = message["to_m"]
        if not isinstance(point, list) or len(point) != 2 or not all(map(is_number, point)):
            return "to_m must be [x, y] in metres"
    if do == "sense":
        if not _is_text(message["sensor"]):
            return "sensor must be text"
        if "target" in message and not _is_text(message["target"]):
            return "target must be a thing ID"
    if do == "wait" and not (is_number(message["duration_s"]) and message["duration_s"] > 0):
        return "duration_s must be a positive number"
    if do == "conclude":
        names = message["explanations"]
        if not _is_text(message["target"]):
            return "target must be a thing ID"
        if not isinstance(names, list) or not names or not all(map(_is_text, names)):
            return "explanations must be a non-empty list of names"
        if not (message.get("response") is None or _is_text(message["response"])):
            return "response must be text"
        steps = message.get("evidence_steps", [])
        if not isinstance(steps, list) or not all(isinstance(s, int) and not isinstance(s, bool) for s in steps):
            return "evidence_steps must be a list of step numbers"
    return None
