"""Load a knowledge folder: what people know about a domain, in words.

Minimal on purpose (M1). M2 brings the full schema of the brief, section 4.5.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from noma.beliefs import Explanation, Kind, Model
from noma.sim.worldfile import WorldFileError, _fail, _keys, _names, read_yaml

SCHEMA = "noma-knowledge/0.1"

# The only place where words become numbers.
WORDS = {"usually": 0.80, "often": 0.50, "sometimes": 0.25, "occasionally": 0.12, "rarely": 0.05, "never": 0.01}
_RANGE_TO_SD = 3.3  # a "typical" range is taken to hold about nine cases in ten


@dataclass
class Knowledge:
    model: Model
    scripted: dict  # fixed rules for the scripted rover
    hash: str


def load_knowledge(folder) -> Knowledge:
    folder = Path(folder)
    digest = hashlib.sha256()
    for name in ("knowledge.yaml", "scripted.yaml"):
        if (folder / name).is_file():
            digest.update((folder / name).read_bytes() + b"\0")
    data = read_yaml(folder / "knowledge.yaml")
    _keys(data, ["schema", "provenance", "kinds"])
    if data["schema"] != SCHEMA:
        _fail(data, f"schema must be {SCHEMA}")
    model = {name: _kind(entry) for name, entry in data["kinds"].items()}
    scripted = read_yaml(folder / "scripted.yaml")
    _check_scripted(scripted)
    return Knowledge(model, scripted, "sha256:" + digest.hexdigest()[:16])


def _word(node, word):
    if word not in WORDS:
        _fail(node, f"'{word}' is not one of {', '.join(WORDS)}")
    return WORDS[word]


def _kind(entry) -> Kind:
    _keys(entry, [], ["blocks", "investigate", "explanations"])
    raw = entry.get("explanations", {})
    kind = Kind(blocks=entry.get("blocks", False), investigate=entry.get("investigate", False))
    properties = {prop for e in raw.values() for prop in e.get("signs", {})}
    for name, e in raw.items():
        _keys(e, ["how_common", "response", "signs"], ["problem", "hazard", "context"])
        kind.explanations[name] = Explanation(name, e["response"], e.get("problem", False), e.get("hazard", False))
        _word(e, e["how_common"])
        for rule in e.get("context", []):
            _keys(rule, ["when", "how_common"])
            _word(rule, rule["how_common"])
        if set(e["signs"]) != properties:
            _fail(e, f"'{name}' must say something about each of {', '.join(sorted(properties))}")
        for prop, sign in e["signs"].items():
            kind.signs.setdefault(prop, {})[name] = _sign(sign)
    for prop, by_name in kind.signs.items():
        if len({isinstance(s, tuple) for s in by_name.values()}) > 1:
            _fail(entry, f"'{prop}' is a number for some explanations and a category for others")

    def commonness(context):
        weights = {}
        for name, e in raw.items():
            word = e["how_common"]
            for rule in e.get("context", []):
                if all(context.get(k) == v for k, v in rule["when"].items()):
                    word = rule["how_common"]
            weights[name] = WORDS[word]
        return weights

    kind.commonness = commonness
    return kind


def _sign(sign):
    if "typically" in sign:
        _keys(sign, ["typically"])
        low, high = sign["typically"]
        if low >= high:
            _fail(sign, "'typically' needs two numbers, smaller first")
        return ((low + high) / 2, (high - low) / _RANGE_TO_SD)
    return {value: _word(sign, word) for value, word in sign.items()}


def _check_scripted(data):
    _keys(data, ["schema", "survey", "examine", "conclude", "before_entering"])
    if data["schema"] != SCHEMA:
        _fail(data, f"schema must be {SCHEMA}")
    _keys(data["survey"], ["sensor", "every_m"])
    for rule in data["examine"]:
        _keys(rule, ["of", "when", "sensor"])
    for rule in data["conclude"]:
        _keys(rule, ["explanation"], ["when"])
    if "when" in data["conclude"][-1]:
        _fail(data["conclude"][-1], "the last rule must have no 'when'")
    for rule in data["before_entering"]:
        _keys(rule, ["of"], ["when", "check", "avoid"])
        if ("check" in rule) == ("avoid" in rule):
            _fail(rule, "give either 'check' or 'avoid'")
    for rule in [*data["examine"], *data["conclude"], *data["before_entering"]]:
        for wanted in rule.get("when", {}).values():
            if isinstance(wanted, dict):
                _keys(wanted, [], ["above", "below"])
            else:
                _names(rule, wanted)


__all__ = ["Knowledge", "WorldFileError", "load_knowledge"]
