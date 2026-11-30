"""Scripted: drive row by row, look around at every stop, examine what matches the fixed rules.

The rules come from the knowledge folder's scripted.yaml. It holds no beliefs.
"""

import math

from noma.agents.base import RESERVE, Agent, Site


def fits(readings: dict, when: dict) -> bool:
    """Do the latest readings meet every condition? A missing reading meets none."""
    for prop, wanted in when.items():
        value = readings.get(prop)
        if value is None:
            return False
        if isinstance(wanted, dict):
            if value <= wanted.get("above", -math.inf) or value >= wanted.get("below", math.inf):
                return False
        elif value not in wanted:
            return False
    return True


class ScriptedAgent(Agent):
    name = "scripted"

    def __init__(self, run_start, knowledge, number=0):
        super().__init__(run_start, knowledge, number)
        self.site = Site(run_start, knowledge)
        self.rules = knowledge.scripted
        self.latest: dict[str, dict] = {}  # thing -> property -> last value read
        self.examined: dict[str, set] = {}  # thing -> sensors already used to examine it
        self.concluded: set[str] = set()
        self.checked: set[tuple] = set()  # (thing, sensor) tried before entering
        self.stops = self._rows()

    def _rows(self):
        """Stops in rows from the bottom up, running right then left."""
        every = max(1, round(self.rules["survey"]["every_m"] / self.site.cell_m))
        stops = []
        for row, y in enumerate(range(every // 2, self.site.height, every)):
            xs = list(range(every // 2, self.site.width, every))
            stops += [(x, y) for x in (xs if row % 2 == 0 else reversed(xs))]
        return stops

    def act(self, observation):
        site = self.site
        site.update(observation)
        for thing in observation["things"]:
            known = self.latest.setdefault(thing["id"], {})
            known.update({r["property"]: r["value"] for r in thing["readings"] if r["value"] is not None})

        survey = self.rules["survey"]["sensor"]
        if site.step == 0:
            return site.sense(survey)  # until it has looked, it knows nowhere to drive
        for thing_id in sorted(set(self.examined) - self.concluded):
            if self._next_examination(thing_id) is None:
                self.concluded.add(thing_id)
                return self._conclude(thing_id)
        if site.left() < RESERVE:
            return site.finish()

        costs, previous = site.routes(self._entry_cost)
        target = self._suspect(costs)
        if target:
            thing_id, sensor, cell = target
            if cell == site.cell:
                self.examined.setdefault(thing_id, set()).add(sensor)
                return site.sense(sensor, thing_id)
            return self._go(cell, previous)
        while self.stops:
            cell = self._near(self.stops[0], costs)
            if cell is not None and cell != site.cell:
                return self._go(cell, previous)
            if not site.looked_here(survey):  # looking around may open the way to a stop still out of reach
                return site.sense(survey)
            self.stops.pop(0)
        return site.finish()

    def _next_examination(self, thing_id):
        """The sensor the first still-unused matching rule calls for, or None."""
        for rule in self.rules["examine"]:
            if (
                rule["of"] == self.site.tracker.type_of[thing_id]
                and rule["sensor"] not in self.examined.get(thing_id, ())
                and fits(self.latest.get(thing_id, {}), rule["when"])
            ):
                return rule["sensor"]
        return None

    def _suspect(self, costs):
        """The cheapest thing to examine: (thing, sensor, where to stand), or None."""
        best = None
        for thing_id in self.site.subjects():
            sensor = self._next_examination(thing_id)
            if sensor is None:
                continue
            x, y = self.site.cell_of_thing[thing_id]
            for dx, dy in self.site.discs[sensor]:
                cell = (x + dx, y + dy)
                if cell in costs and (best is None or (costs[cell], thing_id) < best[0]):
                    best = ((costs[cell], thing_id), thing_id, sensor, cell)
        return best[1:] if best else None

    def _near(self, stop, costs):
        """The reachable cell closest to a stop, or None if nothing is close."""
        reach = self.rules["survey"]["every_m"] / 2 + self.site.cell_m
        cells = [(math.dist(c, stop), costs[c], c) for c in costs]
        distance, _, cell = min(cells)
        here = math.dist(self.site.cell, stop)
        if distance * self.site.cell_m <= reach or distance < here - 1e-9:
            return cell
        return None

    def _entry_rule(self, cell):
        """The first rule about a cell that still applies."""
        thing_id = self.site.thing_at[cell]
        for rule in self.rules["before_entering"]:
            if rule["of"] != self.site.tracker.type_of[thing_id]:
                continue
            if "check" in rule and (thing_id, rule["check"]) in self.checked:
                continue
            if fits(self.latest.get(thing_id, {}), rule.get("when", {})):
                return rule
        return None

    def _entry_cost(self, cell):
        if not self.site.enterable(cell):
            return None
        if cell in self.site.entered:
            return 0.0
        rule = self._entry_rule(cell)
        if rule and rule.get("avoid"):
            return None
        return self.site.sensor_cost(rule["check"]) if rule else 0.0

    def _go(self, cell, previous):
        hop = self.site.first_hop(previous, cell)
        rule = None if hop in self.site.entered else self._entry_rule(hop)
        if rule and "check" in rule:
            thing_id = self.site.thing_at[hop]
            self.checked.add((thing_id, rule["check"]))
            return self.site.sense(rule["check"], thing_id)
        return self.site.drive(hop)

    def _conclude(self, thing_id):
        readings = self.latest.get(thing_id, {})
        kind = self.knowledge.model[self.site.tracker.type_of[thing_id]]
        name = next(r["explanation"] for r in self.rules["conclude"] if fits(readings, r.get("when", {})))
        return self.site.conclude(thing_id, [name], kind.explanations[name].response)
