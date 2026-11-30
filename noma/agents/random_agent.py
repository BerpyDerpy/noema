"""Random: any legal action, picked blindly. It shows what luck alone scores."""

from noma.agents.base import Agent, Site
from noma.sim import rng


class RandomAgent(Agent):
    name = "random"

    def __init__(self, run_start, knowledge, number=0):
        super().__init__(run_start, knowledge, number)
        self.number = number
        self.site = Site(run_start, knowledge)

    def act(self, observation):
        site = self.site
        site.update(observation)
        menu = {"drive": [], "sense": [], "conclude": []}
        for dx, dy in site.hops:
            cell = (site.cell[0] + dx, site.cell[1] + dy)
            if site.inside(cell) and (cell not in site.thing_at or site.enterable(cell)):
                menu["drive"].append(("drive", cell))
        for name, sensor in site.sensors.items():
            if sensor["aim"] == "area":
                menu["sense"].append(("sense", name, None))
                continue
            for dx, dy in site.discs[name]:
                thing_id = site.thing_at.get((site.cell[0] + dx, site.cell[1] + dy))
                if thing_id and site.tracker.reads[name].get(site.tracker.type_of[thing_id]):
                    menu["sense"].append(("sense", name, thing_id))
        for thing_id in site.subjects():
            if site.tracker.steps.get(thing_id):
                for name in site.knowledge.model[site.tracker.type_of[thing_id]].explanations:
                    menu["conclude"].append(("conclude", thing_id, name))
        # Conclusions are free, so an even split would mostly conclude. One action in ten is enough.
        u = rng.uniform(self.number, "random", site.step, "what")
        what = "conclude" if u < 0.1 else "drive" if u < 0.6 else "sense"
        options = menu[what] or menu["sense"]
        pick = options[rng.integer(rng.uniform(self.number, "random", site.step, "which"), 0, len(options) - 1)]
        if pick[0] == "drive":
            return site.drive(pick[1])
        if pick[0] == "sense":
            return site.sense(pick[1], pick[2])
        kind = site.knowledge.model[site.tracker.type_of[pick[1]]]
        return site.conclude(pick[1], [pick[2]], kind.explanations[pick[2]].response)
