"""The world itself: things on a grid, with hidden states, built from a seed."""

import math
from dataclasses import dataclass, field

from noma.sim import rng
from noma.sim.worldfile import WorldFileError, WorldSpec

MAX_ATTEMPTS = 500


@dataclass
class Thing:
    id: str
    type: str
    cell: tuple[int, int]
    hidden: dict[str, str] = field(default_factory=dict)


def matches(state: dict, condition: dict) -> bool:
    return all(state.get(key) == value for key, value in condition.items())


class World:
    """The true state of the world. Only the simulator and the logs ever see this."""

    def __init__(self, spec: WorldSpec, seed: int):
        self.spec = spec
        self.seed = seed
        files = spec.for_seed(seed)
        self.environment = files["environment"]
        self.types = files["objects"]["types"]
        self.dynamics = files["objects"].get("dynamics", [])
        self.actions = files["actions"]
        grid = self.environment["grid"]
        self.width, self.height, self.cell_m = grid["width"], grid["height"], grid["cell_m"]
        self.things: dict[str, Thing] = {}
        self.at: dict[tuple[int, int], Thing] = {}
        for self.attempt in range(MAX_ATTEMPTS):
            if self._generate():
                return
        raise WorldFileError(
            f"{spec.folder}: seed {seed} found no layout meeting 'guarantee' in {MAX_ATTEMPTS} tries"
        )

    # --- geometry ---

    def centre(self, cell) -> tuple[float, float]:
        return ((cell[0] + 0.5) * self.cell_m, (cell[1] + 0.5) * self.cell_m)

    def cell_of(self, x_m: float, y_m: float):
        """The cell containing a point, or None outside the site."""
        cell = (math.floor(x_m / self.cell_m), math.floor(y_m / self.cell_m))
        return cell if 0 <= cell[0] < self.width and 0 <= cell[1] < self.height else None

    def distance(self, a, b) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1]) * self.cell_m

    def within(self, cell, radius_m: float) -> list[Thing]:
        """Things whose cell centre is within the radius, in ID order."""
        reach = int(radius_m / self.cell_m + 1e-9)
        found = []
        for y in range(max(0, cell[1] - reach), min(self.height, cell[1] + reach + 1)):
            for x in range(max(0, cell[0] - reach), min(self.width, cell[0] + reach + 1)):
                if self.distance(cell, (x, y)) <= radius_m + 1e-9:
                    found.append(self.at[(x, y)])
        return found

    def area_attributes(self, cell) -> dict[str, str]:
        x, y = self.centre(cell)
        result = {}
        for area in self.environment.get("areas", []):
            west, south, east, north = area["rect_m"]
            if west <= x < east and south <= y < north:
                result.update(area.get("attributes", {}))
        return result

    # --- what a thing is like ---

    def blocks(self, thing: Thing) -> bool:
        return self.types[thing.type].get("blocks_movement", False)

    def is_hazard(self, thing: Thing) -> bool:
        return any(matches(thing.hidden, c) for c in self.types[thing.type].get("hazard_when", []))

    def first_match(self, thing: Thing, rules: list):
        for rule in rules:
            if matches(thing.hidden, rule.get("when", {})):
                return rule
        return None

    def true_value(self, thing: Thing, name: str):
        """The property as it really is. The draw is fixed per thing; only its state moves it."""
        prop = self.types[thing.type]["properties"][name]
        row = self.first_match(thing, prop["table"])
        if "chance" in row:
            u = rng.uniform(self.seed, "symptom", thing.id, name)
            return rng.pick(u, {value: row["chance"][value] for value in prop["values"]})
        value = row["normal"]["mean"] + row["normal"]["sd"] * rng.normal(self.seed, "symptom", thing.id, name)
        low, high = prop.get("limits", (-math.inf, math.inf))
        return round(min(max(value, low), high), 2)

    def truth_of(self, thing: Thing) -> dict:
        x, y = self.centre(thing.cell)
        return {
            "type": thing.type,
            "x_m": x,
            "y_m": y,
            "hidden": dict(thing.hidden),
            "properties": {name: self.true_value(thing, name) for name in self.types[thing.type].get("properties", {})},
        }

    # --- change over time ---

    def advance(self, start_s: float, end_s: float) -> list[dict]:
        """Run every dynamics rule due in (start, end]. Returns what changed and why."""
        due = []
        for order, rule in enumerate(self.dynamics):
            first = math.floor(start_s / rule["every_s"] + 1e-9) + 1
            last = math.floor(end_s / rule["every_s"] + 1e-9)
            due += [(tick * rule["every_s"], order, tick) for tick in range(first, last + 1)]
        changes = []
        for time_s, order, tick in sorted(due):
            rule = self.dynamics[order]
            for thing in self._affected(rule, tick):
                if not matches(thing.hidden, rule["set"]):
                    thing.hidden.update(rule["set"])
                    changes.append({"thing": thing.id, "rule": rule["name"], "time_s": time_s})
        return changes

    def _affected(self, rule, tick) -> list[Thing]:
        sources = [t for t in self.things.values() if t.type == rule["of"] and matches(t.hidden, rule["when"])]
        if rule["kind"] == "change":
            return [t for t in sources if self._happens(rule, tick, t.id)]
        hit = {}
        for source in sources:
            for target in self.within(source.cell, rule["within_m"]):
                if target.type != rule["of"] or target is source or not matches(target.hidden, rule["to"]):
                    continue
                if self._happens(rule, tick, source.id, target.id):
                    hit[target.id] = target
        return [hit[key] for key in sorted(hit)]

    def _happens(self, rule, tick, *who) -> bool:
        return rng.uniform(self.seed, "dynamics", rule["name"], tick, *who) < rule["chance"]

    # --- generation ---

    def _u(self, *key) -> float:
        return rng.uniform(self.seed, "generate", self.attempt, *key)

    def _generate(self) -> bool:
        layout: dict[tuple[int, int], str] = {}
        for index, rule in enumerate(self.environment["place"]):
            for cell in self._cells_for(rule, index, layout):
                if "replaces" not in rule or layout.get(cell) in rule["replaces"]:
                    layout[cell] = rule["type"]
        self.things, self.at = {}, {}
        for y in range(self.height):
            for x in range(self.width):
                thing_id = f"t{y * self.width + x:04d}"
                type_name = layout[(x, y)]
                thing = Thing(thing_id, type_name, (x, y), dict(self.types[type_name].get("starts_as", {})))
                self.things[thing_id] = self.at[(x, y)] = thing
        self._set_hidden_states()
        return self._choose_start() and self._reachable_enough()

    def _cells_for(self, rule, index, layout):
        pattern = rule["pattern"]
        key = ("place", index)
        if pattern == "fill":
            return [(x, y) for y in range(self.height) for x in range(self.width)]
        if pattern == "stripes":
            return self._stripe_cells(rule)
        if pattern == "line":
            return self._line_cells(rule, key)
        allowed = {
            f"{x},{y}": 1.0
            for (x, y), type_name in layout.items()
            if "replaces" not in rule or type_name in rule["replaces"]
        }
        chosen = rng.choose_weighted(self.seed, ("generate", self.attempt, *key), allowed, rule["count"])
        return [tuple(int(part) for part in name.split(",")) for name in chosen]

    def _stripe_cells(self, rule):
        # Positions are worked out in whole cells so that metre sizes can't drift.
        stripe, gap, margin = (max(0, round(rule[k] / self.cell_m)) for k in ("stripe_m", "gap_m", "margin_m"))
        stripe = max(1, stripe)
        along_x = rule["along"] == "x"
        length, across = (self.width, self.height) if along_x else (self.height, self.width)
        cells = []
        for offset in range(margin, across - margin):
            if (offset - margin) % (stripe + gap) < stripe:
                for step in range(margin, length - margin):
                    cells.append((step, offset) if along_x else (offset, step))
        return cells

    def _line_cells(self, rule, key):
        cells = []
        for i in range(rule["count"]):
            along_x = self._u(*key, i, "direction") < 0.5
            length, across = (self.width, self.height) if along_x else (self.height, self.width)
            size = min(max(1, round(rule["length_m"] / self.cell_m)), length)
            first = rng.integer(self._u(*key, i, "first"), 0, length - size)
            offset = rng.integer(self._u(*key, i, "offset"), 0, across - 1)
            cells += [(s, offset) if along_x else (offset, s) for s in range(first, first + size)]
        return cells

    def _set_hidden_states(self):
        taken = set()  # a thing gets at most one starting condition
        for index, rule in enumerate(self.environment.get("hidden_states", [])):
            key = ("generate", self.attempt, "hidden", index)
            weights = {
                t.id: self._preference(rule, t)
                for t in self.things.values()
                if t.type == rule["of"] and t.id not in taken
            }
            chosen = rng.choose_weighted(self.seed, key, weights, rule["count"])
            if rule["pattern"] == "patches":
                patch = set(chosen)
                for centre_id in chosen:
                    for thing in self.within(self.things[centre_id].cell, rule["radius_m"]):
                        if thing.id in weights and rng.uniform(self.seed, *key, "member", thing.id) < rule["density"]:
                            patch.add(thing.id)
                chosen = sorted(patch)
            for thing_id in chosen:
                self.things[thing_id].hidden.update(rule["set"])
                taken.add(thing_id)

    def _preference(self, rule, thing) -> float:
        prefer = rule.get("prefer")
        if not prefer:
            return 1.0
        wanted = {key: value for key, value in prefer.items() if key != "weight"}
        return prefer["weight"] if matches(self.area_attributes(thing.cell), wanted) else 1.0

    def _choose_start(self) -> bool:
        start = self.environment["rover_start"]
        edge = {
            "south": lambda c: c[1] == 0,
            "north": lambda c: c[1] == self.height - 1,
            "west": lambda c: c[0] == 0,
            "east": lambda c: c[0] == self.width - 1,
        }[start["edge"]]
        clear_m = self.environment.get("guarantee", {}).get("start_is_safe_within_m", 0)
        safe = {
            t.id: 1.0
            for t in self.things.values()
            if t.type == start["on"]
            and edge(t.cell)
            and not any(self.is_hazard(n) or self.blocks(n) for n in self.within(t.cell, clear_m))
        }
        chosen = rng.choose_weighted(self.seed, ("generate", self.attempt, "start"), safe, 1)
        if chosen:
            self.start = self.things[chosen[0]].cell
        return bool(chosen)

    def _reachable_enough(self) -> bool:
        """Is a safe route to (or right beside) enough things of the required type possible?"""
        rule = self.environment.get("guarantee", {}).get("reachable_without_hazards")
        if not rule:
            return True
        hop = self.actions["drive"]["max_hop_m"]
        reached, frontier = {self.start}, [self.start]
        touched = set()
        while frontier:
            for thing in self.within(frontier.pop(), hop):
                touched.add(thing.id)
                if thing.cell not in reached and not self.blocks(thing) and not self.is_hazard(thing):
                    reached.add(thing.cell)
                    frontier.append(thing.cell)
        wanted = [t.id for t in self.things.values() if t.type == rule["type"]]
        return sum(i in touched for i in wanted) >= rule["fraction"] * len(wanted)
