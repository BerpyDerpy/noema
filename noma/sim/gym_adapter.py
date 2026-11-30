"""A thin Gymnasium wrapper over the message contract.

`step` takes either a whole action message or a number from the fixed menu in `self.menu`.
The array observation is a small summary; the full message is in info["observation"].
Reward is always 0: scoring belongs to the M1 harness, not to the world.
"""

import gymnasium
import numpy as np

from noma.sim.engine import Sim
from noma.sim.messages import TERMINATED, action
from noma.sim.worldfile import load_world


class NomaEnv(gymnasium.Env):
    metadata = {"render_modes": []}

    def __init__(self, world_dir, seed: int = 1):
        self.spec_ = load_world(world_dir)
        self._seed = seed
        self._sim = Sim(self.spec_, seed)
        start = self._sim.run_start
        self.menu = self._build_menu(start)
        self.action_space = gymnasium.spaces.Discrete(len(self.menu))
        # x, y, battery, time left. The ceilings are generous because budgets vary by seed.
        high = np.array([start["site"]["width_m"], start["site"]["height_m"], np.inf, np.inf], dtype=np.float32)
        self.observation_space = gymnasium.spaces.Box(np.zeros(4, dtype=np.float32), high, dtype=np.float32)

    @staticmethod
    def _build_menu(start) -> list[tuple]:
        cell = start["site"]["cell_m"]

        def offsets(reach):
            n = int(reach / cell + 1e-9)
            cells = [(x * cell, y * cell) for y in range(-n, n + 1) for x in range(-n, n + 1)]
            return [c for c in cells if c[0] ** 2 + c[1] ** 2 <= reach**2 + 1e-9]

        menu = [("drive", o) for o in offsets(start["drive"]["max_hop_m"]) if o != (0.0, 0.0)]
        for sensor in start["sensors"]:
            if sensor["aim"] == "area":
                menu.append(("sense", sensor["name"], None))
            else:
                menu += [("sense", sensor["name"], o) for o in offsets(sensor["range_m"])]
        return menu + [("wait", 60.0), ("finish",)]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._seed = seed
            self._sim = Sim(self.spec_, seed)
        run_start, observation = self._sim.reset()
        self._places = {(t["x_m"], t["y_m"]): t["id"] for t in run_start["site"]["known_things"]}
        self._observation = observation
        return self._summary(), {"run_start": run_start, "observation": observation}

    def step(self, choice):
        message = choice if isinstance(choice, dict) else self._message(self.menu[int(choice)])
        self._observation, end = self._sim.step(message)
        for thing in self._observation["things"]:
            self._places[(thing["x_m"], thing["y_m"])] = thing["id"]
        terminated = bool(end) and end["reason"] in TERMINATED
        info = {"observation": self._observation, "run_end": end}
        return self._summary(), 0.0, terminated, bool(end) and not terminated, info

    def _message(self, entry):
        step, rover = self._observation["step"], self._observation["rover"]
        if entry[0] == "drive":
            return action(step, "drive", to_m=[rover["x_m"] + entry[1][0], rover["y_m"] + entry[1][1]])
        if entry[0] == "sense":
            if entry[2] is None:
                return action(step, "sense", sensor=entry[1])
            point = (rover["x_m"] + entry[2][0], rover["y_m"] + entry[2][1])
            return action(step, "sense", sensor=entry[1], target=self._places.get(point, "nothing-known-there"))
        if entry[0] == "wait":
            return action(step, "wait", duration_s=entry[1])
        return action(step, "finish")

    def _summary(self):
        rover = self._observation["rover"]
        return np.array(
            [rover["x_m"], rover["y_m"], rover["battery_wh"], rover["time_left_s"]], dtype=np.float32
        )
