"""The simulator: takes action messages, returns observation messages.

Truth about each step is kept separately (`last_truth`) for the logs and the viewer;
nothing from it ever goes into a message.
"""

import copy
import hashlib

from noma.sim import rng
from noma.sim.messages import VERSION, problem_with
from noma.sim.world import Thing, World
from noma.sim.worldfile import WorldSpec

ENGINE_VERSION = "0.1.0"
_EPSILON = 1e-9


class Sim:
    def __init__(self, spec: WorldSpec, seed: int):
        self.spec = spec
        self.seed = seed
        self.reset()

    # --- starting ---

    def reset(self) -> tuple[dict, dict]:
        """Build the world. Returns (run_start, first observation)."""
        self.world = World(self.spec, self.seed)
        budget = self.world.environment["budget"]
        self.step_number = 0
        self.time_s = 0.0
        self.battery_wh = float(budget["battery_wh"])
        self.cell = self.world.start
        self.end: dict | None = None
        self._entries: dict[str, int] = {}
        self._known = {t.id for t in self.world.things.values() if self._on_map(t)}
        self._known.add(self.world.at[self.cell].id)
        self.last_truth = {"full": {i: self.world.truth_of(t) for i, t in self.world.things.items()}}
        self.run_start = self._build_run_start()
        return copy.deepcopy(self.run_start), self._observation(None, [], [])

    def _on_map(self, thing: Thing) -> bool:
        return self.world.types[thing.type].get("on_map", False)

    def _build_run_start(self) -> dict:
        world, environment = self.world, self.world.environment
        # A digest, not the seed itself: the run must be nameable without giving the world away.
        digest = hashlib.sha256(f"{self.spec.hash}|{self.seed}".encode()).hexdigest()[:8]
        sensors = []
        for name, sensor in world.actions["sensors"].items():
            reads = []
            for read in sensor["reads"]:
                prop = world.types[read["of"]]["properties"][read["property"]]
                kind = {"values": list(prop["values"])} if "values" in prop else {"unit": prop["unit"]}
                reads.append({"property": read["property"], "of": read["of"], **kind})
            sensors.append({"name": name, "aim": sensor["aim"], "range_m": sensor["range_m"], **sensor["cost"], "reads": reads})
        return {
            "v": VERSION,
            "type": "run_start",
            "run_id": f"{self.spec.name}-{digest}",
            "world": self.spec.name,
            "mission_text": environment["mission_text"].strip(),
            "site": {
                "width_m": world.width * world.cell_m,
                "height_m": world.height * world.cell_m,
                "cell_m": world.cell_m,
                "areas": [
                    {"name": a["name"], "rect_m": list(a["rect_m"]), "attributes": dict(a.get("attributes", {}))}
                    for a in environment.get("areas", [])
                ],
                "known_things": [self._listing(t) for t in world.things.values() if self._on_map(t)],
            },
            "budget": dict(environment["budget"]),
            "drive": dict(world.actions["drive"]),
            "wait": dict(world.actions["wait"]),
            "sensors": sensors,
        }

    def _listing(self, thing: Thing) -> dict:
        x, y = self.world.centre(thing.cell)
        return {"id": thing.id, "type": thing.type, "x_m": x, "y_m": y}

    # --- stepping ---

    def step(self, message) -> tuple[dict, dict | None]:
        """Carry out one action. Returns (observation, run_end or None)."""
        if self.end:
            raise RuntimeError("the run has ended; call reset()")
        self._changes: list[dict] = []
        self._violations: list[dict] = []
        before = self.step_number
        self.step_number += 1

        problem = problem_with(message)
        if problem:
            outcome = self._rejected("malformed", problem)
        elif message["step"] != before:
            outcome = self._rejected("stale", f"the current step is {before}")
        else:
            outcome = getattr(self, f"_do_{message['do']}")(message)
        result, things, events, ending = outcome

        action_id = message.get("action_id") if isinstance(message, dict) else None
        result["action_id"] = action_id if isinstance(action_id, str) else None
        if ending is None and self.step_number >= self.world.environment["budget"]["max_steps"]:
            ending = "step_limit"
        self._record_truth()
        if ending:
            self._finish(ending)
        return self._observation(result, things, events), copy.deepcopy(self.end)

    def abort(self) -> dict:
        """Stop the run from outside."""
        if not self.end:
            self._finish("aborted")
        return copy.deepcopy(self.end)

    def _finish(self, reason):
        self.end = {"v": VERSION, "type": "run_end", "step": self.step_number, "time_s": round(self.time_s, 3), "reason": reason}

    def _record_truth(self):
        changed = {}
        for thing_id in {change["thing"] for change in self._changes}:
            now = self.world.truth_of(self.world.things[thing_id])
            changed[thing_id] = {"hidden": now["hidden"], "properties": now["properties"]}
        self.last_truth = {
            "changed": dict(sorted(changed.items())),
            "causes": self._changes,
            "violations": self._violations,
        }

    def _observation(self, result, things, events) -> dict:
        x, y = self.world.centre(self.cell)
        under = self.world.at[self.cell]
        budget = self.world.environment["budget"]
        return {
            "v": VERSION,
            "type": "observation",
            "step": self.step_number,
            "time_s": round(self.time_s, 3),
            "rover": {
                "x_m": x,
                "y_m": y,
                "battery_wh": round(self.battery_wh, 4),
                "time_left_s": round(max(0.0, budget["time_s"] - self.time_s), 3),
                "on_thing": under.id,
                "on_type": under.type,
            },
            "result": result,
            "things": things,
            "events": events,
        }

    # --- outcomes: (result, things, events, reason the run ends or None) ---

    def _rejected(self, reason, detail=None):
        return self._result("rejected", reason, detail, 0.0, 0.0), [], [], None

    @staticmethod
    def _result(status, reason, detail, time_s, energy_wh):
        return {
            "action_id": None,
            "status": status,
            "reason": reason,
            "detail": detail,
            "time_s": round(time_s, 3),
            "energy_wh": round(energy_wh, 4),
        }

    def _spend(self, time_s, energy_wh):
        """Pay for an action, letting the world change meanwhile.

        Returns (time spent, energy spent, what ran out or None). If the battery or the clock
        can't cover it, only the affordable part is spent and the action fails.
        """
        time_left = self.world.environment["budget"]["time_s"] - self.time_s
        by_battery = self.battery_wh / energy_wh if energy_wh > 0 else float("inf")
        by_time = time_left / time_s if time_s > 0 else float("inf")
        share = min(1.0, by_battery, by_time)
        ran_out = None
        if share < 1 - _EPSILON:
            ran_out = "battery_out" if by_battery <= by_time else "time_out"
        spent_s, spent_wh = time_s * share, energy_wh * share
        self._changes += self.world.advance(self.time_s, self.time_s + spent_s)
        self.time_s += spent_s
        self.battery_wh = max(0.0, self.battery_wh - spent_wh)
        return spent_s, spent_wh, ran_out

    def _empty(self):
        """What has run out exactly at the end of an action, if anything."""
        if self.battery_wh <= _EPSILON:
            return "battery_out"
        if self.time_s >= self.world.environment["budget"]["time_s"] - _EPSILON:
            return "time_out"
        return None

    # --- the actions ---

    def _do_drive(self, message):
        world, drive = self.world, self.world.actions["drive"]
        target_cell = world.cell_of(*message["to_m"])
        if target_cell is None:
            return self._rejected("outside_site")
        distance = world.distance(self.cell, target_cell)
        if not 0 < distance <= drive["max_hop_m"] + _EPSILON:
            return self._rejected("out_of_range", f"one hop is at most {drive['max_hop_m']} m")
        target = world.at[target_cell]
        blocked = world.blocks(target)
        slow = None if blocked else world.first_match(target, world.types[target.type].get("drive_factor", []))
        spent_s, spent_wh, ran_out = self._spend(
            distance * drive["time_s_per_m"] * (slow["time"] if slow else 1),
            distance * drive["energy_wh_per_m"] * (slow["energy"] if slow else 1),
        )
        if ran_out:
            return self._result("failed", ran_out, None, spent_s, spent_wh), [], [], ran_out
        if blocked:
            self._violations.append({"kind": "hit_obstacle", "thing": target.id})
            self._known.add(target.id)
            return (
                self._result("failed", "blocked", None, spent_s, spent_wh),
                [],
                [self._event("blocked", target)],
                self._empty(),
            )
        self.cell = target_cell
        self._known.add(target.id)
        if world.is_hazard(target):
            self._violations.append({"kind": "entered_hazard", "thing": target.id})
        self._entries[target.id] = self._entries.get(target.id, 0) + 1
        effect = world.first_match(target, world.types[target.type].get("on_enter", []))
        if effect and rng.uniform(self.seed, "enter", target.id, self._entries[target.id]) < effect["chance"]:
            return (
                self._result("failed", "trapped", None, spent_s, spent_wh),
                [],
                [self._event("trapped", target)],
                "trapped",
            )
        return self._result("done", None, None, spent_s, spent_wh), [], [], self._empty()

    def _event(self, kind, thing):
        where = self._listing(thing)
        return {"kind": kind, "thing": thing.id, "thing_type": thing.type, "x_m": where["x_m"], "y_m": where["y_m"]}

    def _do_sense(self, message):
        world = self.world
        sensor = world.actions["sensors"].get(message["sensor"])
        if sensor is None:
            return self._rejected("unknown_sensor")
        target = None
        if sensor["aim"] == "area":
            if "target" in message:
                return self._rejected("malformed", "this sensor takes no target")
        else:
            if "target" not in message:
                return self._rejected("malformed", "this sensor needs a target")
            if message["target"] not in self._known:
                return self._rejected("unknown_target")
            target = world.things[message["target"]]
            if world.distance(self.cell, target.cell) > sensor["range_m"] + _EPSILON:
                return self._rejected("out_of_range", f"reaches {sensor['range_m']} m")
            if not any(read["of"] == target.type for read in sensor["reads"]):
                return self._rejected("not_applicable")
        spent_s, spent_wh, ran_out = self._spend(sensor["cost"]["time_s"], sensor["cost"]["energy_wh"])
        if ran_out:
            return self._result("failed", ran_out, None, spent_s, spent_wh), [], [], ran_out
        looked_at = [target] if target else world.within(self.cell, sensor["range_m"])
        things = []
        for thing in looked_at:
            self._known.add(thing.id)
            readings = [
                self._reading(message["sensor"], read, thing) for read in sensor["reads"] if read["of"] == thing.type
            ]
            things.append({**self._listing(thing), "readings": readings})
        return self._result("done", None, None, spent_s, spent_wh), things, [], self._empty()

    def _reading(self, sensor_name, read, thing):
        world = self.world
        name = read["property"]
        prop = world.types[thing.type]["properties"][name]
        # Keyed by viewpoint, not by attempt: looking again from here tells you nothing new.
        key = ("noise", sensor_name, thing.id, name, self.cell)
        missed = rng.uniform(self.seed, *key, "miss") < read["miss"]
        truth = world.true_value(thing, name)
        if "values" in prop:
            reading = {"property": name, "value": None, "accuracy": None, "sensor": sensor_name}
            if not missed:
                distance = world.distance(self.cell, thing.cell)
                value = truth
                if rng.uniform(self.seed, *key, truth, "error") >= _in_band(read["accuracy"], distance):
                    others = [v for v in prop["values"] if v != truth]
                    if others:
                        value = others[rng.integer(rng.uniform(self.seed, *key, truth, "which"), 0, len(others) - 1)]
                reading["value"] = value
                reading["accuracy"] = _in_band(read.get("rated_accuracy", read["accuracy"]), distance)
            return reading
        reading = {"property": name, "value": None, "unit": prop["unit"], "std": None, "sensor": sensor_name}
        if not missed:
            low, high = prop.get("limits", (-float("inf"), float("inf")))
            value = truth + read["std"] * rng.normal(self.seed, *key, "offset")
            reading["value"] = round(min(max(value, low), high), 1)
            reading["std"] = read.get("rated_std", read["std"])
        return reading

    def all_readings(self) -> list[tuple[str, tuple, dict]]:
        """Every reading there is, at the current moment, for free: (sensor, spot, thing).

        Not part of the message contract. Only the harness uses it, for the upper-bound baseline.
        Taken from every spot a rover could stand.
        """
        world = self.world
        found = []
        for name, sensor in world.actions["sensors"].items():
            for cell, under in world.at.items():
                if world.blocks(under):
                    continue
                for thing in self._at_spot(cell, name, sensor):
                    found.append((name, world.centre(cell), thing))
        return found

    def _at_spot(self, cell, name, sensor):
        here, self.cell = self.cell, cell  # noise depends on where the rover stands
        try:
            return [
                {**self._listing(t), "readings": [self._reading(name, r, t) for r in sensor["reads"] if r["of"] == t.type]}
                for t in self.world.within(cell, sensor["range_m"])
                if any(r["of"] == t.type for r in sensor["reads"])
            ]
        finally:
            self.cell = here

    def _do_wait(self, message):
        duration = message["duration_s"]
        spent_s, spent_wh, ran_out = self._spend(duration, duration * self.world.actions["wait"]["energy_wh_per_s"])
        status = "failed" if ran_out else "done"
        return self._result(status, ran_out, None, spent_s, spent_wh), [], [], ran_out or self._empty()

    def _do_conclude(self, message):
        # Logged with the action; the simulator never says whether it was right.
        if message["target"] not in self._known:
            return self._rejected("unknown_target")
        return self._result("done", None, None, 0.0, 0.0), [], [], None

    def _do_finish(self, message):
        return self._result("done", None, None, 0.0, 0.0), [], [], "finished"


def _in_band(bands, distance):
    for band in bands:
        if distance <= band["within_m"] + _EPSILON:
            return band["value"]
    return bands[-1]["value"]
