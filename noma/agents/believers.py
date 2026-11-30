"""Baselines that keep beliefs: probability / cost, information gain, and the all-readings-free bound.

They share everything except how they value an option, so differences in score come from that.
"""

from noma.agents.base import LOOK_MORE_ABOVE, NEVER_ENTER_ABOVE, RESERVE, Agent, Site

SETTLED = 0.85  # conclude once one response is this likely
ANSWER_ABOVE = 0.5  # at the end, answer anything read whose best explanation beats this


class Believer(Agent):
    def __init__(self, run_start, knowledge, number=0):
        super().__init__(run_start, knowledge, number)
        self.site = Site(run_start, knowledge)
        self.told: dict[str, str] = {}  # thing -> response last concluded
        self.plan = None  # (sensor, thing or None, cell to stand on)
        self.closing = False

    # --- what a subclass decides ---

    def value(self, sensor, things, spot) -> float:
        """What a reading of these things from this spot is worth."""
        raise NotImplementedError

    def rank(self, value, cost) -> float:
        return value / cost

    # --- the loop ---

    def act(self, observation):
        site = self.site
        site.update(observation)
        if not self.closing and site.left() < RESERVE:
            self.closing = True
        message = self._next_conclusion()
        if message:
            return message
        if not self.closing:
            if observation["things"] or observation["events"] or self.plan is None:
                self.plan = None
            costs, previous = site.routes()
            if self.plan and self.plan[2] not in costs:
                self.plan = None
            if self.plan is None:
                self.plan = self._choose(costs)
            if self.plan:
                return self._carry_out(previous)
            self.closing = True
            message = self._next_conclusion()
            if message:
                return message
        return site.finish()

    def _carry_out(self, previous):
        site = self.site
        sensor, thing_id, cell = self.plan
        if cell == site.cell:
            self.plan = None
            return site.sense(sensor, thing_id)
        hop = site.first_hop(previous, cell)
        chance = site.hazard(hop)
        if chance > LOOK_MORE_ABOVE:
            check = site.next_check(hop)
            if check:
                return site.sense(check, site.thing_at[hop])
            if chance > NEVER_ENTER_ABOVE:
                site.bad.add(hop)  # can't make sure of it: plan around
                self.plan = None
                return self._after_giving_up()
        return site.drive(hop)

    def _after_giving_up(self):
        costs, previous = self.site.routes()
        self.plan = self._choose(costs)
        if self.plan:
            return self._carry_out(previous)
        self.closing = True
        return self._next_conclusion() or self.site.finish()

    def _next_conclusion(self):
        tracker = self.site.tracker
        for thing_id in self.site.subjects():
            if not tracker.steps.get(thing_id):
                continue
            chances = tracker.chances(thing_id)
            name = max(chances, key=chances.get)
            kind = self.knowledge.model[tracker.type_of[thing_id]]
            response = kind.explanations[name].response
            if self.told.get(thing_id) == response:
                continue
            if chances[name] > (ANSWER_ABOVE if self.closing else SETTLED):
                self.told[thing_id] = response
                return self.site.conclude(thing_id, [name], response)
        return None

    # --- options ---

    def unsettled(self, thing_id):
        """Something never read is always unsettled, however sure the starting chances look."""
        if not self.site.tracker.steps.get(thing_id):
            return True
        return max(self.site.tracker.by_response(thing_id).values()) < SETTLED

    def _choose(self, costs):
        """The best reading to take next: (sensor, thing or None, cell), or None if none is worth it."""
        site = self.site
        subjects = self.site.subjects()
        by_cell = {site.cell_of_thing[t]: t for t in subjects}
        affordable = site.left() - RESERVE / 2
        best, best_rank = None, 0.0
        for sensor, entry in site.sensors.items():
            own_cost = site.sensor_cost(sensor)
            if entry["aim"] == "area":
                for cell, cost in costs.items():
                    things = self._in_view(sensor, cell, by_cell)
                    best, best_rank = self._better(best, best_rank, sensor, None, things, cell, cost + own_cost, affordable)
                continue
            for thing_id in subjects:
                if not site.tracker.reads[sensor].get(site.tracker.type_of[thing_id]):
                    continue
                x, y = site.cell_of_thing[thing_id]
                stands = [(costs[c], c) for dx, dy in site.discs[sensor] if (c := (x + dx, y + dy)) in costs]
                stands = [s for s in stands if not site.tracker.was_read(thing_id, sensor, site.centre(s[1]))]
                if stands:
                    cost, cell = min(stands)
                    best, best_rank = self._better(
                        best, best_rank, sensor, thing_id, [thing_id], cell, cost + own_cost, affordable)
        return best or self._explore(costs, affordable)

    def _explore(self, costs, affordable):
        """No reading in reach is worth taking: look where most unseen cells would come into view."""
        site = self.site
        best, best_rank = None, 0.0
        for sensor, entry in site.sensors.items():
            if entry["aim"] != "area":
                continue
            for cell, cost in costs.items():
                cost += site.sensor_cost(sensor)
                if cost > affordable or site.looked_from(cell, sensor):
                    continue
                around = ((cell[0] + dx, cell[1] + dy) for dx, dy in site.discs[sensor])
                unseen = sum(site.inside(c) and c not in site.thing_at for c in around)
                if unseen / cost > best_rank:
                    best, best_rank = (sensor, None, cell), unseen / cost
        return best

    def _in_view(self, sensor, cell, by_cell):
        site = self.site
        spot = site.centre(cell)
        found = []
        for dx, dy in site.discs[sensor]:
            thing_id = by_cell.get((cell[0] + dx, cell[1] + dy))
            if thing_id and not site.tracker.was_read(thing_id, sensor, spot):
                found.append(thing_id)
        return found

    def _better(self, best, best_rank, sensor, thing_id, things, cell, cost, affordable):
        if not things or cost > affordable:
            return best, best_rank
        value = self.value(sensor, things, self.site.centre(cell))
        if value <= 0:
            return best, best_rank
        rank = self.rank(value, cost)
        return ((sensor, thing_id, cell), rank) if rank > best_rank else (best, best_rank)

    def report(self):
        tracker = self.site.tracker
        return {"beliefs": {t: dict(tracker.chances(t)) for t in self.site.subjects() if tracker.steps.get(t)}}


class ProbabilityOverCost(Believer):
    """The classic troubleshooting rule: check the likeliest trouble first, allowing for what checking costs."""

    name = "prob/cost"
    WORTH_CHECKING = 0.10

    def value(self, sensor, things, spot):
        tracker = self.site.tracker
        total = 0.0
        for thing_id in things:
            # Each test is done once per thing, and never on one that's already decided.
            if tracker.was_read(thing_id, sensor) or not self.unsettled(thing_id):
                continue
            chance = tracker.total(thing_id, "problem")
            if chance > self.WORTH_CHECKING:
                total += chance
        return total


class InformationGain(Believer):
    """Pure information gain: the reading expected to remove the most uncertainty, whatever it costs."""

    name = "info gain"
    LEAST_BITS = 0.02

    def value(self, sensor, things, spot):
        tracker = self.site.tracker
        bits = sum(tracker.expected_gain(t, sensor, spot) for t in things)
        return bits if bits >= self.LEAST_BITS else 0.0

    def rank(self, value, cost):
        return value - cost * 1e-6  # cost only breaks ties


class InformationGainPerCost(InformationGain):
    name = "info/cost"

    def rank(self, value, cost):
        return value / cost


class AllReadingsFree(Believer):
    """Upper bound: handed every reading there is, at no cost. Only its reasoning can be wrong."""

    name = "free readings"
    free_readings = True

    def take_everything(self, readings):
        """Entries of (sensor, spot, thing as in an observation)."""
        for sensor, spot, thing in readings:
            self.site._place(thing)
            self.site.tracker.observe(thing, sensor, spot, 0)

    def act(self, observation):
        self.site.update(observation)
        self.closing = True
        return self._next_conclusion() or self.site.finish()
