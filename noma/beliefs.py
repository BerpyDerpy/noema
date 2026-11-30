"""How likely each explanation is, given the readings so far.

Generic: a Model says what each explanation predicts, a Tracker weighs it against readings.
The baselines build their Model from the knowledge base (noma/knowledge.py). The scorer makes
its own yardstick from the true world files (noma/bench/scoring.py), which no agent ever sees.

Two things from the message contract shape the arithmetic:
- what a thing shows is fixed; only the sensor errs, and differently from each spot. So several
  readings of one property are first combined into one opinion about what the thing shows.
- repeating a reading from the same spot adds nothing, so a repeat replaces the old reading.
"""

import math
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import product

_FLOOR = 0.01  # chance given to a value the model doesn't mention
_GUESS_ACCURACY = 0.8  # for a sensor not used yet
_BINS = 10


@dataclass(frozen=True)
class Explanation:
    name: str
    response: str
    problem: bool = False  # something to report
    hazard: bool = False  # dangerous to drive onto


@dataclass
class Kind:
    """What is known about one type of thing."""

    explanations: dict[str, Explanation] = field(default_factory=dict)
    commonness: object = None  # function: context -> {explanation: weight}
    # property -> explanation -> {value: chance}, or (mean, sd) for a number
    signs: dict[str, dict[str, object]] = field(default_factory=dict)
    blocks: bool = False
    investigate: bool = False


Model = dict[str, Kind]


def normalise(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    return {name: weight / total for name, weight in weights.items()}


def entropy(chances) -> float:
    return -sum(p * math.log2(p) for p in chances if p > 0)


class Tracker:
    def __init__(self, model: Model, run_start: dict):
        self.model = model
        self.areas = run_start["site"]["areas"]
        self.values = {}  # (type, property) -> possible values, or None for numbers
        self.reads = {}  # sensor -> type -> properties
        for sensor in run_start["sensors"]:
            by_type = self.reads.setdefault(sensor["name"], defaultdict(list))
            for read in sensor["reads"]:
                self.values[(read["of"], read["property"])] = read.get("values")
                by_type[read["of"]].append(read["property"])
        self.type_of: dict[str, str] = {}
        self.place: dict[str, tuple] = {}
        self._evidence: dict[str, dict] = defaultdict(dict)  # thing -> (property, sensor, spot) -> (value, error)
        self._read_at: dict[str, set] = defaultdict(set)  # thing -> (sensor, spot)
        self.steps: dict[str, list[int]] = defaultdict(list)  # thing -> steps that read it
        self._rated: dict[tuple, dict] = defaultdict(dict)  # (sensor, type, property) -> distance -> error
        self._posterior: dict[str, dict] = {}
        self._signature: dict[str, tuple] = {}
        self._gain_cache: dict[tuple, float] = {}

    # --- taking things in ---

    def meet(self, thing: dict):
        self.type_of[thing["id"]] = thing["type"]
        self.place[thing["id"]] = (thing["x_m"], thing["y_m"])

    def observe(self, thing: dict, sensor: str, spot: tuple, step: int):
        """One entry of an observation's `things`, seen from `spot`."""
        self.meet(thing)
        thing_id = thing["id"]
        self._read_at[thing_id].add((sensor, spot))
        for reading in thing["readings"]:
            if reading["value"] is None:
                continue
            error = reading["accuracy"] if "accuracy" in reading else reading["std"]
            distance = round(math.dist(spot, self.place[thing_id]), 1)
            self._rated[(sensor, thing["type"], reading["property"])][distance] = error
            self._evidence[thing_id][(reading["property"], sensor, spot)] = (reading["value"], error)
            if not self.steps[thing_id] or self.steps[thing_id][-1] != step:
                self.steps[thing_id].append(step)
        self._posterior.pop(thing_id, None)
        self._signature.pop(thing_id, None)

    def forget(self, thing_id: str):
        """Drop the evidence about a thing (it has changed)."""
        for store in (self._evidence, self._read_at, self._posterior, self._signature):
            store.pop(thing_id, None)

    def refresh(self, thing_id: str):
        """Work the chances out afresh next time (how common things are has moved)."""
        self._posterior.pop(thing_id, None)

    def was_read(self, thing_id: str, sensor: str, spot: tuple | None = None) -> bool:
        taken = self._read_at.get(thing_id, ())
        return (sensor, spot) in taken if spot else any(name == sensor for name, _ in taken)

    # --- beliefs ---

    def context(self, thing_id: str) -> dict:
        x, y = self.place[thing_id]
        found = {}
        for area in self.areas:
            west, south, east, north = area["rect_m"]
            if west <= x < east and south <= y < north:
                found.update(area["attributes"])
        return found

    def chances(self, thing_id: str) -> dict[str, float]:
        """Explanation -> how likely. Empty if the model has nothing to say about this type."""
        if thing_id not in self._posterior:
            self._posterior[thing_id] = self._weigh(thing_id)
        return self._posterior[thing_id]

    def by_response(self, thing_id: str) -> dict[str, float]:
        kind = self.model[self.type_of[thing_id]]
        totals = defaultdict(float)
        for name, chance in self.chances(thing_id).items():
            totals[kind.explanations[name].response] += chance
        return totals

    def total(self, thing_id: str, attribute: str) -> float:
        """Chance that the true explanation is a `problem` or a `hazard`."""
        kind = self.model.get(self.type_of[thing_id])
        if not kind:
            return 0.0
        return sum(p for name, p in self.chances(thing_id).items() if getattr(kind.explanations[name], attribute))

    def _weigh(self, thing_id):
        kind = self.model.get(self.type_of[thing_id])
        if not kind or not kind.explanations:
            return {}
        logs = {n: math.log(w) for n, w in normalise(kind.commonness(self.context(thing_id))).items() if w > 0}
        # In a fixed order: a set's order differs between processes, and so would the rounding.
        for prop in sorted({key[0] for key in self._evidence[thing_id]}):
            if prop not in kind.signs:
                continue
            for name in logs:
                logs[name] += self._log_fit(thing_id, kind, prop, name)
        top = max(logs.values())
        return normalise({name: math.exp(value - top) for name, value in logs.items()})

    def _readings(self, thing_id, prop):
        return [reading for (p, _, _), reading in self._evidence[thing_id].items() if p == prop]

    def _log_fit(self, thing_id, kind, prop, name):
        values = self.values[(self.type_of[thing_id], prop)]
        if values:
            shown = self._shown(thing_id, kind, prop, name, values)
            return math.log(max(sum(shown.values()), 1e-12))
        mean, sd = kind.signs[prop][name]
        precision, centre = self._combine(thing_id, prop)
        variance = sd * sd + 1 / precision
        return -0.5 * math.log(variance) - (centre - mean) ** 2 / (2 * variance)

    def _shown(self, thing_id, kind, prop, name, values):
        """value -> chance that the thing shows it under this explanation, times the fit of the readings."""
        dist = kind.signs[prop][name]
        shown = normalise({v: max(dist.get(v, 0.0), _FLOOR) for v in values})
        for value, accuracy in self._readings(thing_id, prop):
            for v in values:
                shown[v] *= _read_chance(value, v, accuracy, len(values))
        return shown

    def _combine(self, thing_id, prop):
        """Several noisy numbers as one: (precision, centre)."""
        precision = weighted = 0.0
        for value, std in self._readings(thing_id, prop):
            p = 1 / max(std, 0.1) ** 2
            precision += p
            weighted += p * value
        return precision, (weighted / precision if precision else 0.0)

    # --- what a reading would be worth ---

    def expected_gain(self, thing_id: str, sensor: str, spot: tuple) -> float:
        """Bits of uncertainty about the explanation that a reading is expected to remove."""
        kind = self.model.get(self.type_of[thing_id])
        if not kind or self.was_read(thing_id, sensor, spot):
            return 0.0
        props = [p for p in self.reads[sensor].get(self.type_of[thing_id], []) if p in kind.signs]
        if not props:
            return 0.0
        distance = math.dist(spot, self.place[thing_id])
        errors = tuple(self._expected_error(sensor, thing_id, p, distance) for p in props)
        key = (self._sign(thing_id), sensor, errors)
        if key not in self._gain_cache:
            self._gain_cache[key] = self._gain(thing_id, kind, props, errors)
        return self._gain_cache[key]

    def _sign(self, thing_id):
        """Two things with the same signature are in the same position, so share answers."""
        if thing_id not in self._signature:
            evidence = sorted((key[0], str(r[0]), r[1]) for key, r in self._evidence[thing_id].items())
            context = sorted(self.context(thing_id).items())
            self._signature[thing_id] = (self.type_of[thing_id], tuple(context), tuple(evidence))
        return self._signature[thing_id]

    def _expected_error(self, sensor, thing_id, prop, distance):
        seen = self._rated.get((sensor, self.type_of[thing_id], prop))
        if not seen:
            return None
        return seen[min(seen, key=lambda d: (abs(d - distance), d))]

    def _gain(self, thing_id, kind, props, errors):
        prior = self.chances(thing_id)
        tables = []  # per property: explanation -> list of outcome chances
        for prop, error in zip(props, errors):
            values = self.values[(self.type_of[thing_id], prop)]
            if values:
                tables.append(self._category_outcomes(thing_id, kind, prop, values, error or _GUESS_ACCURACY))
            else:
                tables.append(self._number_outcomes(thing_id, kind, prop, error))
        remaining = 0.0
        for outcome in product(*(range(len(next(iter(t.values())))) for t in tables)):
            joint = {}
            for name, p in prior.items():
                for table, index in zip(tables, outcome):
                    p *= table[name][index]
                joint[name] = p
            total = sum(joint.values())
            if total > 0:
                remaining += total * entropy(p / total for p in joint.values())
        return max(0.0, entropy(prior.values()) - remaining)

    def _category_outcomes(self, thing_id, kind, prop, values, accuracy):
        table = {}
        for name in kind.explanations:
            shown = normalise(self._shown(thing_id, kind, prop, name, values))
            table[name] = [
                sum(p * _read_chance(r, v, accuracy, len(values)) for v, p in shown.items()) for r in values
            ]
        return table

    def _number_outcomes(self, thing_id, kind, prop, std):
        precision, centre = self._combine(thing_id, prop)
        spread = {}
        for name in kind.explanations:
            mean, sd = kind.signs[prop][name]
            noise = std if std is not None else sd / 2
            p = 1 / sd**2 + precision
            middle = (mean / sd**2 + centre * precision) / p
            spread[name] = (middle, math.sqrt(1 / p + noise**2))
        low = min(m - 2 * s for m, s in spread.values())
        high = max(m + 2 * s for m, s in spread.values())
        edges = [low + (high - low) * i / _BINS for i in range(1, _BINS)]
        table = {}
        for name, (middle, sd) in spread.items():
            below = [0.0] + [0.5 * (1 + math.erf((e - middle) / (sd * math.sqrt(2)))) for e in edges] + [1.0]
            table[name] = [b - a for a, b in zip(below, below[1:])]
        return table


def _read_chance(reading, true_value, accuracy, count):
    """Chance of this reading if the thing really shows true_value. A wrong one picks evenly."""
    if count == 1:
        return 1.0
    accuracy = min(max(accuracy, 0.01), 0.999)
    return accuracy if reading == true_value else (1 - accuracy) / (count - 1)
