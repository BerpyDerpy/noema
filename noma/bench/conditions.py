"""Named variations of a world: conditions along the seed axes (P34) and matched pairs (P35).

A world folder may hold conditions.yaml. Held-out conditions live in a file of the user's own,
in the same format, passed with --conditions-file. Nothing here makes or reads locked seeds.
"""

from dataclasses import dataclass
from pathlib import Path

from noma.sim.world import World
from noma.sim.worldfile import WorldFileError, WorldSpec, _fail, _keys, read_yaml, with_changes

SCHEMA = "noma-conditions/0.1"
AXES = ("layout", "pairing", "parameters", "rule_flips")
BASE = "base"


@dataclass
class Condition:
    name: str
    axis: str
    spec: WorldSpec


@dataclass
class PairSpec:
    """Two worlds alike but for one visible setting."""

    name: str
    low: Condition
    high: Condition
    attribute: str
    area: str
    expect: list[dict]


@dataclass
class Pairing:
    """One seed's two worlds, and whether they really are a pair."""

    seed: int
    problem: str | None
    twins: list[str]  # things in the changed area whose hidden state is the same in both


def load_conditions(spec: WorldSpec, path=None) -> tuple[dict[str, Condition], dict[str, PairSpec]]:
    path = Path(path) if path else spec.folder / "conditions.yaml"
    conditions = {BASE: Condition(BASE, "layout", spec)}
    if not path.is_file():
        return conditions, {}
    data = read_yaml(path)
    _keys(data, ["schema"], ["axes", "pairs"])
    if data["schema"] != SCHEMA:
        _fail(data, f"schema must be {SCHEMA}")
    for axis, entries in data.get("axes", {}).items():
        if axis not in AXES:
            _fail(data, f"unknown axis '{axis}' (use {', '.join(AXES)})")
        for name, changes in entries.items():
            if name in conditions:
                _fail(data, f"two conditions are called '{name}'")
            for change in changes:
                _keys(change, ["set", "to"])
            conditions[name] = Condition(name, axis, with_changes(spec, changes))
    pairs = {}
    for name, entry in data.get("pairs", {}).items():
        _keys(entry, ["area", "attribute", "low", "high"], ["expect"])
        for rule in entry.get("expect", []):
            _keys(rule, ["explanation", "more_in"])
            if rule["more_in"] not in ("low", "high"):
                _fail(rule, "'more_in' must be low or high")
        areas = spec.raw["environment"].get("areas", [])
        index = next((i for i, a in enumerate(areas) if a["name"] == entry["area"]), None)
        if index is None:
            _fail(entry, f"no area is called '{entry['area']}'")
        where = f"environment/areas/{index}/attributes/{entry['attribute']}"
        halves = [
            Condition(f"{name}:{entry[side]}", "pair", with_changes(spec, [{"set": where, "to": entry[side]}]))
            for side in ("low", "high")
        ]
        pairs[name] = PairSpec(name, *halves, entry["attribute"], entry["area"], entry.get("expect", []))
    return conditions, pairs


# --- matched pairs --------------------------------------------------------------------


def match(pair: PairSpec, seed: int) -> Pairing:
    """Build both worlds for a seed and check they differ only in what the setting leads to."""
    worlds = []
    for half in (pair.low, pair.high):
        try:
            worlds.append(World(half.spec, seed))
        except WorldFileError as error:
            return Pairing(seed, f"no layout: {error}", [])
    low, high = worlds
    problem = None
    if low.attempt != high.attempt:
        problem = f"different layout draw ({low.attempt} and {high.attempt})"
    elif {i: t.type for i, t in low.things.items()} != {i: t.type for i, t in high.things.items()}:
        problem = "different layout"
    elif low.start != high.start:
        problem = "different starting place"
    elif low.environment["budget"] != high.environment["budget"]:
        problem = "different budget"
    if problem:
        return Pairing(seed, problem, [])
    area = next(a for a in low.environment["areas"] if a["name"] == pair.area)
    west, south, east, north = area["rect_m"]
    twins = []
    for thing_id, thing in low.things.items():
        x, y = low.centre(thing.cell)
        if west <= x < east and south <= y < north and thing.hidden and thing.hidden == high.things[thing_id].hidden:
            twins.append(thing_id)
    return Pairing(seed, None, twins)
