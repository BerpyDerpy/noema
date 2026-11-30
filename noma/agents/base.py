"""What every baseline shares: the agent interface, a picture of the site, and getting around.

An agent is given messages and the knowledge folder, nothing else.
"""

import heapq
import math

from noma.beliefs import Tracker
from noma.knowledge import Knowledge
from noma.sim.messages import action

# How cautious every belief-using baseline is about where it drives.
LOOK_MORE_ABOVE = 0.02  # hazard chance above which it takes another reading first, if it can
NEVER_ENTER_ABOVE = 0.10
NOT_WORTH_CHECKING = 0.90  # surer than this that it's dangerous: go round without checking
RESERVE = 0.04  # stop with this share of battery or time left
_NOMINAL_TOLERANCE = 1.5  # a hop this many times dearer than normal means bad going


class Agent:
    """Base class. `act` gets an observation and returns an action message.

    `report` is the hook for scores only the agent can know; the harness calls it after the run.
    Any key may be left out: fallbacks, overrides, override_impasses, pulls, wakeups,
    guardrail_rejections (counts), beliefs (thing -> explanation -> chance), decision_seconds (list).
    """

    name = "agent"
    free_readings = False  # the harness hands over every reading at the start (upper bound only)

    def __init__(self, run_start: dict, knowledge: Knowledge, number: int = 0):
        self.start = run_start
        self.knowledge = knowledge

    def act(self, observation: dict) -> dict:
        raise NotImplementedError

    def report(self) -> dict:
        return {}


class Site:
    """What the agent knows about the place, and route planning over it."""

    def __init__(self, run_start: dict, knowledge: Knowledge):
        self.start = run_start
        self.knowledge = knowledge
        self.cell_m = run_start["site"]["cell_m"]
        self.width = round(run_start["site"]["width_m"] / self.cell_m)
        self.height = round(run_start["site"]["height_m"] / self.cell_m)
        self.sensors = {s["name"]: s for s in run_start["sensors"]}
        self.tracker = Tracker(knowledge.model, run_start)
        self.thing_at: dict[tuple, str] = {}
        self.cell_of_thing: dict[str, tuple] = {}
        self.entered: set[tuple] = set()
        self.bad: set[tuple] = set()  # found blocked or unsafe by driving
        for thing in run_start["site"]["known_things"]:
            self._place(thing)
        hop = run_start["drive"]["max_hop_m"]
        n = int(hop / self.cell_m + 1e-9) + 1
        self.hops = [
            (dx, dy) for dx in range(-n, n + 1) for dy in range(-n, n + 1)
            if (dx, dy) != (0, 0) and math.hypot(dx, dy) * self.cell_m <= hop + 1e-9
        ]
        self.discs = {name: self._disc(s["range_m"]) for name, s in self.sensors.items()}
        self.cell = None
        self._pending = None  # the action whose observation comes next

    def _disc(self, radius_m):
        n = int(radius_m / self.cell_m + 1e-9)
        return [
            (dx, dy) for dx in range(-n, n + 1) for dy in range(-n, n + 1)
            if math.hypot(dx, dy) * self.cell_m <= radius_m + 1e-9
        ]

    def _place(self, thing):
        cell = self.to_cell(thing["x_m"], thing["y_m"])
        self.thing_at[cell] = thing["id"]
        self.cell_of_thing[thing["id"]] = cell
        self.tracker.meet(thing)

    def to_cell(self, x_m, y_m):
        return (math.floor(x_m / self.cell_m), math.floor(y_m / self.cell_m))

    def centre(self, cell):
        return ((cell[0] + 0.5) * self.cell_m, (cell[1] + 0.5) * self.cell_m)

    def inside(self, cell):
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height

    # --- taking in an observation ---

    def sent(self, message):
        self._pending = message
        return message

    def update(self, observation: dict):
        rover, result = observation["rover"], observation["result"]
        self.step = observation["step"]
        self.battery_wh, self.time_left_s = rover["battery_wh"], rover["time_left_s"]
        self.cell = self.to_cell(rover["x_m"], rover["y_m"])
        self._place({"id": rover["on_thing"], "type": rover["on_type"], "x_m": rover["x_m"], "y_m": rover["y_m"]})
        self.entered.add(self.cell)
        sent, self._pending = self._pending, None
        for event in observation["events"]:
            self._place({"id": event["thing"], "type": event["thing_type"], "x_m": event["x_m"], "y_m": event["y_m"]})
            self.bad.add(self.cell_of_thing[event["thing"]])
        if sent and sent["do"] == "drive" and result["status"] == "done":
            nominal = self.start["drive"]["energy_wh_per_m"] * self.cell_m * math.sqrt(2)
            if result["energy_wh"] > _NOMINAL_TOLERANCE * nominal:
                self.bad.add(self.cell)
        for thing in observation["things"]:
            self._place(thing)
            self.tracker.observe(thing, sent["sensor"], (rover["x_m"], rover["y_m"]), observation["step"])

    # --- costs, as a share of what the run started with, so battery and time add up ---

    def cost(self, energy_wh, time_s):
        budget = self.start["budget"]
        return energy_wh / budget["battery_wh"] + time_s / budget["time_s"]

    def sensor_cost(self, name):
        return self.cost(self.sensors[name]["energy_wh"], self.sensors[name]["time_s"])

    def drive_cost(self, metres):
        drive = self.start["drive"]
        return self.cost(metres * drive["energy_wh_per_m"], metres * drive["time_s_per_m"])

    def left(self):
        """The scarcer of battery and time, as a share of the start."""
        budget = self.start["budget"]
        return min(self.battery_wh / budget["battery_wh"], self.time_left_s / budget["time_s"])

    # --- what stands where ---

    def kind(self, cell):
        return self.knowledge.model.get(self.tracker.type_of[self.thing_at[cell]]) if cell in self.thing_at else None

    def enterable(self, cell):
        """Known, and not something in the way. Says nothing about hazards."""
        kind = self.kind(cell)
        return kind is not None and not kind.blocks and cell not in self.bad

    def hazard(self, cell):
        return 0.0 if cell in self.entered and cell not in self.bad else self.tracker.total(self.thing_at[cell], "hazard")

    def subjects(self):
        return [
            thing_id for thing_id, type_name in self.tracker.type_of.items()
            if type_name in self.knowledge.model and self.knowledge.model[type_name].investigate
        ]

    def looked_from(self, cell, sensor):
        """Has this area sensor been used from that cell? (It always lists the cell it stands on.)"""
        return self.tracker.was_read(self.thing_at[cell], sensor, self.centre(cell))

    def looked_here(self, sensor):
        return self.looked_from(self.cell, sensor)

    # --- routes ---

    def next_check(self, cell):
        """The cheapest reading of a cell not yet taken from here, as a sensor name, or None."""
        thing_id = self.thing_at[cell]
        spot = self.centre(self.cell)
        for name in sorted(self.sensors, key=self.sensor_cost):
            if (
                self.tracker.reads[name].get(self.tracker.type_of[thing_id])
                and math.dist(spot, self.centre(cell)) <= self.sensors[name]["range_m"] + 1e-9
                and not self.tracker.was_read(thing_id, name, spot)
            ):
                return name
        return None

    def _entry_cost(self, cell):
        """Expected extra cost of making sure of a cell, or None if it's out of bounds."""
        if not self.enterable(cell):
            return None
        chance = self.hazard(cell)
        if chance <= LOOK_MORE_ABOVE:
            return 0.0
        kind_name = self.tracker.type_of[self.thing_at[cell]]
        checks = [
            self.sensor_cost(n) for n in self.sensors
            if self.sensors[n]["aim"] == "thing" and self.tracker.reads[n].get(kind_name)
            and not self.tracker.was_read(self.thing_at[cell], n)
        ]
        if chance > NEVER_ENTER_ABOVE and (not checks or chance > NOT_WORTH_CHECKING):
            return None
        return (min(checks) if checks else 0.0) + chance * 0.05

    def routes(self, entry_cost=None):
        """From here to every cell that can be reached: cell -> cost, and cell -> previous cell."""
        entry_cost = entry_cost or self._entry_cost
        costs, previous = {self.cell: 0.0}, {}
        queue, extra = [(0.0, self.cell)], {}
        while queue:
            so_far, cell = heapq.heappop(queue)
            if so_far > costs[cell]:
                continue
            for dx, dy in self.hops:
                to = (cell[0] + dx, cell[1] + dy)
                if not self.inside(to):
                    continue
                if to not in extra:
                    extra[to] = entry_cost(to)
                if extra[to] is None:
                    continue
                total = so_far + self.drive_cost(math.hypot(dx, dy) * self.cell_m) + extra[to]
                if total < costs.get(to, math.inf) - 1e-12:
                    costs[to], previous[to] = total, cell
                    heapq.heappush(queue, (total, to))
        return costs, previous

    @staticmethod
    def first_hop(previous, goal):
        while previous[goal] in previous:
            goal = previous[goal]
        return goal

    # --- building actions ---

    def drive(self, cell):
        return self.sent(action(self.step, "drive", to_m=list(self.centre(cell))))

    def sense(self, sensor, thing_id=None):
        extra = {"target": thing_id} if self.sensors[sensor]["aim"] == "thing" else {}
        return self.sent(action(self.step, "sense", sensor=sensor, **extra))

    def conclude(self, thing_id, explanations, response):
        return self.sent(action(
            self.step, "conclude", target=thing_id, explanations=explanations, response=response,
            evidence_steps=list(self.tracker.steps[thing_id]),
        ))

    def finish(self):
        return self.sent(action(self.step, "finish"))
