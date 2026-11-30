from pathlib import Path

import pytest
import yaml

from noma.sim.engine import Sim
from noma.sim.messages import action
from noma.sim.worldfile import load_world

ROOT = Path(__file__).parent.parent
WORLDS = ["farm", "workshop"]


@pytest.fixture(params=WORLDS)
def spec(request):
    return load_world(ROOT / "worlds" / request.param)


@pytest.fixture
def farm():
    return load_world(ROOT / "worlds" / "farm")


# A tiny world with made-up names, so engine tests don't depend on tuned world numbers.
TINY = {
    "environment": {
        "schema": "noma-world/0.1", "name": "tiny", "mission_text": "Look around.",
        "grid": {"width": 5, "height": 4, "cell_m": 1.0},
        "budget": {"battery_wh": 100, "time_s": 10000, "max_steps": 50},
        "development_seeds": {"from": 1, "to": 9},
        "areas": [{"name": "everywhere", "rect_m": [0, 0, 5, 4], "attributes": {"mood": "calm"}}],
        "rover_start": {"edge": "west", "on": "base"},
        "place": [{"type": "base", "pattern": "fill"}],
        "hidden_states": [],
    },
    "objects": {
        "schema": "noma-world/0.1",
        "types": {
            "base": {
                "on_map": True,
                "hidden": {"kind": ["plain", "odd"]},
                "starts_as": {"kind": "plain"},
                "properties": {
                    "tint": {"values": ["red", "blue"], "table": [
                        {"when": {"kind": "odd"}, "chance": {"red": 1.0, "blue": 0.0}},
                        {"chance": {"red": 0.0, "blue": 1.0}}]},
                    "heat": {"unit": "deg", "limits": [0, 100], "table": [{"normal": {"mean": 50, "sd": 0}}]},
                },
            },
            "wall": {"blocks_movement": True},
        },
        "dynamics": [],
    },
    "actions": {
        "schema": "noma-world/0.1",
        "drive": {"max_hop_m": 1.0, "time_s_per_m": 10, "energy_wh_per_m": 1},
        "wait": {"energy_wh_per_s": 0.001},
        "sensors": {
            "wide": {"aim": "area", "range_m": 2.0, "cost": {"time_s": 5, "energy_wh": 0.5},
                     "reads": [{"property": "tint", "of": "base", "accuracy": [{"within_m": 2, "value": 1.0}], "miss": 0.0}]},
            "near": {"aim": "thing", "range_m": 1.0, "cost": {"time_s": 20, "energy_wh": 2},
                     "reads": [{"property": "tint", "of": "base", "accuracy": [{"within_m": 1, "value": 1.0}], "miss": 0.0},
                               {"property": "heat", "of": "base", "std": 0, "miss": 0.0}]},
        },
    },
    "display": {"schema": "noma-world/0.1", "types": {"base": {"colour": "#fff", "symbol": ""}, "wall": {"colour": "#000", "symbol": ""}}},
}


class Tiny:
    """Builds variations of the tiny world: tiny(lambda w: ...) edits the settings first."""

    def __init__(self, folder):
        self.folder = folder
        self.count = 0

    def files(self, edit=None):
        world = yaml.safe_load(yaml.safe_dump(TINY))
        if edit:
            edit(world)
        self.count += 1
        path = self.folder / f"tiny{self.count}"
        path.mkdir()
        for name, data in world.items():
            (path / f"{name}.yaml").write_text(yaml.safe_dump(data))
        return path

    def __call__(self, edit=None, seed=1):
        return Sim(load_world(self.files(edit)), seed)


@pytest.fixture
def tiny(tmp_path):
    return Tiny(tmp_path)


def do(sim, what, **fields):
    return sim.step(action(sim.step_number, what, **fields))


def hop(sim, dx, dy):
    c = sim.world.cell_m
    x, y = sim.world.centre(sim.cell)
    return do(sim, "drive", to_m=[x + dx * c, y + dy * c])


def beside(sim):
    """A neighbouring thing the rover can hop to, and the (dx, dy) to it."""
    for dx, dy in ((1, 0), (0, 1), (0, -1), (-1, 0)):
        thing = sim.world.at.get((sim.cell[0] + dx, sim.cell[1] + dy))
        if thing:
            return thing, dx, dy
