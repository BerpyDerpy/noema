"""Load a world folder and check it thoroughly.

Anything wrong raises WorldFileError naming the file and line, so a typo in a data
file never turns into a silently different world.
"""

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from noma.sim import rng

SCHEMA = "noma-world/0.1"
FILES = ("environment", "objects", "actions", "display")


class WorldFileError(Exception):
    pass


# --- reading YAML, remembering line numbers -----------------------------------------


class Node(dict):
    """A mapping that remembers where it came from."""

    file = "?"
    line = 0


class _Loader(yaml.SafeLoader):
    pass


# Plain YAML reads on/off/yes/no as booleans. Those are ordinary names here.
_Loader.yaml_implicit_resolvers = {
    first: [(tag, regexp) for tag, regexp in resolvers if tag != "tag:yaml.org,2002:bool"]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
for _first, _word in (("t", "true"), ("f", "false")):
    _Loader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(f"^{_word}$"), [_first])


def _mapping(loader, yaml_node):
    node = Node()
    node.file = loader.name
    node.line = yaml_node.start_mark.line + 1
    for key_node, value_node in yaml_node.value:
        key = loader.construct_object(key_node, deep=True)
        if key in node:
            raise WorldFileError(f"{loader.name}:{key_node.start_mark.line + 1}: '{key}' appears twice")
        node[key] = loader.construct_object(value_node, deep=True)
    return node


_Loader.add_constructor("tag:yaml.org,2002:map", _mapping)


def read_yaml(path: Path) -> Node:
    if not path.is_file():
        raise WorldFileError(f"{path}: file is missing")
    with open(path, encoding="utf-8") as stream:
        loader = _Loader(stream)
        try:
            data = loader.get_single_data()
        except yaml.YAMLError as error:
            raise WorldFileError(f"{path}: {error}") from error
        finally:
            loader.dispose()
    if not isinstance(data, Node):
        raise WorldFileError(f"{path}: expected a mapping at the top")
    return data


# --- per-world settings: {range: [a, b]} and {choose: {...}} --------------------------


def resolve(value, seed: int, path: str = ""):
    """Replace every {range} and {choose} with the value this seed draws for it."""
    if isinstance(value, dict):
        if set(value) == {"range"}:
            low, high = value["range"]
            u = rng.uniform(seed, "setting", path)
            if isinstance(low, int) and isinstance(high, int):
                return rng.integer(u, low, high)
            return round(low + u * (high - low), 3)
        if set(value) == {"choose"}:
            return rng.pick(rng.uniform(seed, "setting", path), value["choose"])
        result = Node({k: resolve(v, seed, f"{path}/{k}") for k, v in value.items()})
        result.file, result.line = getattr(value, "file", "?"), getattr(value, "line", 0)
        return result
    if isinstance(value, list):
        return [resolve(v, seed, f"{path}/{i}") for i, v in enumerate(value)]
    return value


# --- checking -------------------------------------------------------------------------


def _fail(node, message):
    raise WorldFileError(f"{getattr(node, 'file', '?')}:{getattr(node, 'line', 0)}: {message}")


def _keys(node, required=(), optional=()):
    if not isinstance(node, dict):
        raise WorldFileError(f"expected a mapping, found {node!r}")
    for key in required:
        if key not in node:
            _fail(node, f"'{key}' is missing")
    for key in node:
        if key not in required and key not in optional:
            _fail(node, f"unknown key '{key}'")


def _check_settings(value):
    """Check the shape of {range} and {choose} wherever they appear."""
    if isinstance(value, dict):
        if "range" in value:
            _keys(value, ["range"])
            ends = value["range"]
            ok = isinstance(ends, list) and len(ends) == 2 and all(_is_number(e) for e in ends)
            if not ok or ends[0] > ends[1]:
                _fail(value, "range needs two numbers, smaller first")
        elif "choose" in value:
            _keys(value, ["choose"])
            _chances(value, value["choose"])
        else:
            for item in value.values():
                _check_settings(item)
    elif isinstance(value, list):
        for item in value:
            _check_settings(item)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _number(node, key, low=None, high=None, above=None, whole=False):
    value = node[key]
    if not _is_number(value) or (whole and not isinstance(value, int)):
        _fail(node, f"'{key}' must be a {'whole ' if whole else ''}number, found {value!r}")
    if (low is not None and value < low) or (high is not None and value > high) or (
        above is not None and value <= above
    ):
        _fail(node, f"'{key}' is out of bounds: {value}")


def _name(node, value):
    if not isinstance(value, str) or not value:
        _fail(node, f"expected a name, found {value!r} (put quotes around it?)")


def _names(node, values):
    if not isinstance(values, list) or not values:
        _fail(node, "expected a list of names")
    for value in values:
        _name(node, value)
    if len(set(values)) != len(values):
        _fail(node, "a name appears twice")


def _chances(node, chances):
    if not isinstance(chances, dict) or not chances:
        _fail(node, "expected name: chance pairs")
    for name, chance in chances.items():
        _name(node, name)
        if not _is_number(chance) or not 0 <= chance <= 1:
            _fail(node, f"chance of '{name}' must be between 0 and 1")
    if abs(sum(chances.values()) - 1) > 1e-6:
        _fail(node, f"chances add to {sum(chances.values()):.3f}, not 1")


def _type(node, types, name):
    if name not in types:
        _fail(node, f"unknown thing type '{name}'")


def _state(node, types, type_name, state):
    """A {variable: value} condition or assignment for one thing type."""
    if not isinstance(state, dict):
        _fail(node, "expected {hidden variable: value}")
    hidden = types[type_name].get("hidden", {})
    for variable, value in state.items():
        if variable not in hidden:
            _fail(node, f"'{type_name}' has no hidden variable '{variable}'")
        if value not in hidden[variable]:
            _fail(node, f"'{value}' is not a value of '{variable}'")


def _check_objects(objects):
    _keys(objects, ["schema", "types"], ["dynamics"])
    types = objects["types"]
    for type_name, spec in types.items():
        _name(objects, type_name)
        _keys(
            spec,
            [],
            ["on_map", "blocks_movement", "hidden", "starts_as", "drive_factor", "on_enter", "hazard_when", "properties"],
        )
        for flag in ("on_map", "blocks_movement"):
            if not isinstance(spec.get(flag, False), bool):
                _fail(spec, f"'{flag}' must be true or false")
        hidden = spec.get("hidden", {})
        for values in hidden.values():
            _names(spec, values)
        starts_as = spec.get("starts_as", {})
        _state(spec, types, type_name, starts_as)
        if set(starts_as) != set(hidden):
            _fail(spec, "'starts_as' must give every hidden variable a value")
        for rule in spec.get("drive_factor", []):
            _keys(rule, ["time", "energy"], ["when"])
            _state(rule, types, type_name, rule.get("when", {}))
            _number(rule, "time", above=0)
            _number(rule, "energy", above=0)
        for rule in spec.get("on_enter", []):
            _keys(rule, ["effect", "chance"], ["when"])
            _state(rule, types, type_name, rule.get("when", {}))
            _number(rule, "chance", 0, 1)
            if rule["effect"] != "trap":
                _fail(rule, f"unknown effect '{rule['effect']}'")
        for condition in spec.get("hazard_when", []):
            _state(condition, types, type_name, condition)
        for prop in spec.get("properties", {}).values():
            _check_property(prop, types, type_name)
    names = set()
    for rule in objects.get("dynamics", []):
        _check_dynamics(rule, types)
        if rule["name"] in names:
            _fail(rule, f"two dynamics rules are called '{rule['name']}'")
        names.add(rule["name"])


def _check_property(prop, types, type_name):
    category = "values" in prop
    _keys(prop, ["table"] + (["values"] if category else ["unit"]), [] if category else ["limits"])
    if category:
        _names(prop, prop["values"])
    elif "limits" in prop:
        limits = prop["limits"]
        if not isinstance(limits, list) or len(limits) != 2 or not all(map(_is_number, limits)) or limits[0] >= limits[1]:
            _fail(prop, "'limits' needs two numbers, smaller first")
    if not prop["table"]:
        _fail(prop, "the table is empty")
    for row in prop["table"]:
        _keys(row, ["chance" if category else "normal"], ["when"])
        _state(row, types, type_name, row.get("when", {}))
        if category:
            _chances(row, row["chance"])
            if set(row["chance"]) != set(prop["values"]):
                _fail(row, "chances must cover exactly the property's values")
        else:
            _keys(row["normal"], ["mean", "sd"])
            _number(row["normal"], "mean")
            _number(row["normal"], "sd", low=0)
    if "when" in prop["table"][-1]:
        _fail(prop["table"][-1], "the last row must have no 'when' (it catches everything else)")
    if any("when" not in row for row in prop["table"][:-1]):
        _fail(prop, "only the last row may leave out 'when'")


def _check_dynamics(rule, types):
    common = ["name", "kind", "of", "when", "every_s", "chance", "set"]
    if rule.get("kind") == "spread":
        _keys(rule, common + ["to", "within_m"])
    elif rule.get("kind") == "change":
        _keys(rule, common)
    else:
        _fail(rule, "'kind' must be change or spread")
    _type(rule, types, rule["of"])
    for key in ("when", "to", "set"):
        _state(rule, types, rule["of"], rule.get(key, {}))
    _number(rule, "every_s", above=0)
    _number(rule, "chance", 0, 1)
    if "within_m" in rule:
        _number(rule, "within_m", above=0)


def _check_actions(actions, types, cell_m):
    _keys(actions, ["schema", "drive", "wait", "sensors"])
    drive = actions["drive"]
    _keys(drive, ["max_hop_m", "time_s_per_m", "energy_wh_per_m"])
    if not cell_m <= drive["max_hop_m"] < 2 * cell_m:
        _fail(drive, "'max_hop_m' must reach the next cell but not the one after")
    _number(drive, "time_s_per_m", above=0)
    _number(drive, "energy_wh_per_m", above=0)
    _keys(actions["wait"], ["energy_wh_per_s"])
    _number(actions["wait"], "energy_wh_per_s", low=0)
    for name, sensor in actions["sensors"].items():
        _name(actions, name)
        _keys(sensor, ["aim", "range_m", "cost", "reads"])
        if sensor["aim"] not in ("area", "thing"):
            _fail(sensor, "'aim' must be area or thing")
        _number(sensor, "range_m", low=0)
        _keys(sensor["cost"], ["time_s", "energy_wh"])
        _number(sensor["cost"], "time_s", above=0)
        _number(sensor["cost"], "energy_wh", low=0)
        seen = set()
        for read in sensor["reads"]:
            _check_read(read, sensor, types)
            if (read["of"], read["property"]) in seen:
                _fail(read, "the sensor reads this property twice")
            seen.add((read["of"], read["property"]))


def _check_read(read, sensor, types):
    _keys(read, ["property", "of", "miss"], ["accuracy", "rated_accuracy", "std", "rated_std"])
    _type(read, types, read["of"])
    prop = types[read["of"]].get("properties", {}).get(read["property"])
    if prop is None:
        _fail(read, f"'{read['of']}' has no property '{read['property']}'")
    _number(read, "miss", 0, 1)
    wanted, unwanted = ("accuracy", "std") if "values" in prop else ("std", "accuracy")
    if wanted not in read:
        _fail(read, f"'{read['property']}' needs '{wanted}'")
    if unwanted in read or f"rated_{unwanted}" in read:
        _fail(read, f"'{unwanted}' does not fit '{read['property']}'")
    for key in ("std", "rated_std"):
        if key in read:
            _number(read, key, low=0)
    for key in ("accuracy", "rated_accuracy"):
        if key not in read:
            continue
        previous = -1.0
        for band in read[key]:
            _keys(band, ["within_m", "value"])
            _number(band, "within_m", low=0)
            _number(band, "value", 0, 1)
            if band["within_m"] <= previous:
                _fail(band, "bands must go from near to far")
            previous = band["within_m"]
        if previous < sensor["range_m"]:
            _fail(read, f"'{key}' does not cover the sensor's range")


_PLACE_KEYS = {
    "fill": [],
    "stripes": ["along", "stripe_m", "gap_m", "margin_m"],
    "line": ["count", "length_m"],
    "scatter": ["count"],
}
_HIDDEN_KEYS = {"scatter": ["count"], "patches": ["count", "radius_m", "density"]}


def _check_environment(environment, types):
    _keys(
        environment,
        ["schema", "name", "mission_text", "grid", "budget", "development_seeds", "rover_start", "place"],
        ["areas", "hidden_states", "guarantee"],
    )
    _name(environment, environment["name"])
    _name(environment, environment["mission_text"])
    grid = environment["grid"]
    _keys(grid, ["width", "height", "cell_m"])
    _number(grid, "width", low=2, whole=True)
    _number(grid, "height", low=2, whole=True)
    _number(grid, "cell_m", above=0)
    _keys(environment["budget"], ["battery_wh", "time_s", "max_steps"])
    _number(environment["budget"], "battery_wh", above=0)
    _number(environment["budget"], "time_s", above=0)
    _number(environment["budget"], "max_steps", low=1, whole=True)
    _keys(environment["development_seeds"], ["from", "to"])
    _number(environment["development_seeds"], "from", low=0, whole=True)
    _number(environment["development_seeds"], "to", low=0, whole=True)

    attributes = {}
    for area in environment.get("areas", []):
        _keys(area, ["name", "rect_m"], ["attributes"])
        _name(area, area["name"])
        rect = area["rect_m"]
        if not isinstance(rect, list) or len(rect) != 4 or not all(map(_is_number, rect)) or rect[0] >= rect[2] or rect[1] >= rect[3]:
            _fail(area, "'rect_m' must be [west, south, east, north]")
        for key, value in area.get("attributes", {}).items():
            _name(area, value)
            attributes.setdefault(key, set()).add(value)

    start = environment["rover_start"]
    _keys(start, ["edge", "on"])
    if start["edge"] not in ("north", "south", "east", "west"):
        _fail(start, "'edge' must be north, south, east or west")
    _type(start, types, start["on"])

    places = environment["place"]
    if not places or places[0].get("pattern") != "fill":
        _fail(environment, "the first 'place' step must fill the grid")
    for rule in places:
        if rule.get("pattern") not in _PLACE_KEYS:
            _fail(rule, f"unknown pattern '{rule.get('pattern')}'")
        _keys(rule, ["type", "pattern"] + _PLACE_KEYS[rule["pattern"]], ["replaces"])
        _type(rule, types, rule["type"])
        for name in rule.get("replaces", []):
            _type(rule, types, name)
        if "along" in rule and rule["along"] not in ("x", "y"):
            _fail(rule, "'along' must be x or y")
        for key in ("stripe_m", "length_m"):
            if key in rule:
                _number(rule, key, above=0)
        for key in ("gap_m", "margin_m"):
            if key in rule:
                _number(rule, key, low=0)
        if "count" in rule:
            _number(rule, "count", low=0, whole=True)

    for rule in environment.get("hidden_states", []):
        if rule.get("pattern") not in _HIDDEN_KEYS:
            _fail(rule, f"unknown pattern '{rule.get('pattern')}'")
        _keys(rule, ["of", "pattern", "set"] + _HIDDEN_KEYS[rule["pattern"]], ["prefer"])
        _type(rule, types, rule["of"])
        _state(rule, types, rule["of"], rule["set"])
        _number(rule, "count", low=0, whole=True)
        if "radius_m" in rule:
            _number(rule, "radius_m", low=0)
            _number(rule, "density", 0, 1)
        if "prefer" in rule:
            prefer = rule["prefer"]
            if "weight" not in prefer or len(prefer) < 2:
                _fail(prefer, "'prefer' needs an area attribute and a weight")
            _number(prefer, "weight", above=0)
            for key in prefer:
                if key != "weight" and key not in attributes:
                    _fail(prefer, f"no area has an attribute '{key}'")

    guarantee = environment.get("guarantee", {})
    if guarantee:
        _keys(guarantee, [], ["start_is_safe_within_m", "reachable_without_hazards"])
        if "start_is_safe_within_m" in guarantee:
            _number(guarantee, "start_is_safe_within_m", low=0)
        if "reachable_without_hazards" in guarantee:
            rule = guarantee["reachable_without_hazards"]
            _keys(rule, ["type", "fraction"])
            _type(rule, types, rule["type"])
            _number(rule, "fraction", 0, 1)


def _check_display(display, types):
    _keys(display, ["schema", "types"], ["truth"])
    if set(display["types"]) != set(types):
        _fail(display, "'types' must list exactly the thing types")
    for look in display["types"].values():
        _keys(look, ["colour", "symbol"])
    for rule in display.get("truth", []):
        _keys(rule, ["of", "when", "colour"])
        _type(rule, types, rule["of"])
        _state(rule, types, rule["of"], rule["when"])


# --- the public part ------------------------------------------------------------------


@dataclass
class WorldSpec:
    """A world folder as written: {range} and {choose} not yet drawn."""

    folder: Path
    raw: dict
    hash: str
    changes: list = field(default_factory=list)  # settings replaced by a condition (noma/bench)

    @property
    def name(self) -> str:
        return self.raw["environment"]["name"]

    def is_development_seed(self, seed: int) -> bool:
        limits = self.raw["environment"]["development_seeds"]
        return limits["from"] <= seed <= limits["to"]

    def for_seed(self, seed: int) -> dict:
        """The world's settings with every {range} and {choose} drawn and checked."""
        files = {name: resolve(data, seed, name) for name, data in self.raw.items()}
        _check(files)
        return files


def _check(files):
    for data in files.values():
        if data.get("schema") != SCHEMA:
            _fail(data, f"schema must be {SCHEMA}")
    _check_objects(files["objects"])
    types = files["objects"]["types"]
    _check_environment(files["environment"], types)
    _check_actions(files["actions"], types, files["environment"]["grid"]["cell_m"])
    _check_display(files["display"], types)


def load_world(folder) -> WorldSpec:
    folder = Path(folder)
    raw = {name: read_yaml(folder / f"{name}.yaml") for name in FILES}
    for data in raw.values():
        _check_settings(data)
    digest = hashlib.sha256()
    for name in FILES:
        if name != "display":  # colours don't change the world
            digest.update((folder / f"{name}.yaml").read_bytes() + b"\0")
    spec = WorldSpec(folder, raw, "sha256:" + digest.hexdigest()[:16])
    spec.for_seed(1)  # check once with some settings drawn, so errors show at load time
    return spec


# --- variations ----------------------------------------------------------------------


def with_changes(spec: WorldSpec, changes: list[dict]) -> WorldSpec:
    """The same world with some settings replaced. `set` is a path such as environment/place/1/gap_m."""
    raw = copy.deepcopy(spec.raw)
    plain = []
    for change in changes:
        value = copy.deepcopy(change["to"])
        _put(raw, change["set"], value)
        plain.append({"set": change["set"], "to": _plain(value)})
    if raw["environment"].get("development_seeds") != spec.raw["environment"]["development_seeds"]:
        raise WorldFileError("a condition may not change which seeds are development seeds")
    _check_settings(raw)
    changes = spec.changes + plain
    digest = hashlib.sha256((spec.hash + json.dumps(plain, sort_keys=True)).encode()).hexdigest()[:16]
    result = WorldSpec(spec.folder, raw, "sha256:" + digest, changes)
    result.for_seed(1)
    return result


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return [_plain(v) for v in value] if isinstance(value, list) else value


def _put(raw, path, value):
    *parts, last = path.split("/")
    node = raw
    for part in parts:
        try:
            node = node[int(part)] if isinstance(node, list) else node[part]
        except (KeyError, IndexError, ValueError, TypeError):
            raise WorldFileError(f"condition: there is no '{path}'") from None
    if isinstance(node, list) and last.isdigit() and int(last) < len(node):
        node[int(last)] = value
    elif isinstance(node, dict):
        node[last] = value  # may add a setting the world file omits; the checker judges it
    else:
        raise WorldFileError(f"condition: there is no '{path}'")
