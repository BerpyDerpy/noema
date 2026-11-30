"""A wanderer, only for exercising the simulator. The real baselines come in M1.

It uses nothing but the messages, and its choices are repeatable for a given number.
"""

from noma.sim import rng
from noma.sim.messages import action


class DemoAgent:
    def __init__(self, run_start: dict, number: int = 0):
        self.start = run_start
        self.number = number
        self.places = {t["id"]: (t["x_m"], t["y_m"], t["type"]) for t in run_start["site"]["known_things"]}

    def act(self, observation: dict) -> dict:
        step, rover = observation["step"], observation["rover"]
        for thing in observation["things"]:
            self.places[thing["id"]] = (thing["x_m"], thing["y_m"], thing["type"])
        options = []
        cell = self.start["site"]["cell_m"]
        for dx, dy in ((cell, 0), (-cell, 0), (0, cell), (0, -cell)):
            options += [("drive", {"to_m": [rover["x_m"] + dx, rover["y_m"] + dy]})] * 4
        for sensor in self.start["sensors"]:
            if sensor["aim"] == "area":
                options.append(("sense", {"sensor": sensor["name"]}))
                continue
            kinds = {read["of"] for read in sensor["reads"]}
            for thing_id, (x, y, kind) in sorted(self.places.items()):
                near = (x - rover["x_m"]) ** 2 + (y - rover["y_m"]) ** 2 <= sensor["range_m"] ** 2 + 1e-9
                if near and kind in kinds:
                    options.append(("sense", {"sensor": sensor["name"], "target": thing_id}))
        u = rng.uniform(self.number, "demo", step)
        do, fields = options[rng.integer(u, 0, len(options) - 1)]
        return action(step, do, **fields)
