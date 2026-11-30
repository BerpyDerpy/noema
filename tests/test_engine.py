import json

import pytest
from conftest import beside, do, hop

from noma.sim.engine import Sim
from noma.sim.demo_agent import DemoAgent
from noma.sim.messages import action


# --- costs and budgets ---

def test_drive_costs_and_moves(tiny):
    sim = tiny()
    _, dx, dy = beside(sim)
    x, y = sim.world.centre(sim.cell)
    obs, end = hop(sim, dx, dy)
    assert obs["result"]["status"] == "done" and end is None
    assert (obs["rover"]["x_m"], obs["rover"]["y_m"]) == (x + dx, y + dy)
    assert obs["time_s"] == 10 and obs["rover"]["battery_wh"] == 99


def test_slow_cells_cost_more(tiny):
    sim = tiny(lambda w: w["objects"]["types"]["base"].update(drive_factor=[{"time": 3, "energy": 2}]))
    _, dx, dy = beside(sim)
    obs, _ = hop(sim, dx, dy)
    assert obs["result"]["time_s"] == 30 and obs["result"]["energy_wh"] == 2


def test_battery_out(tiny):
    sim = tiny(lambda w: w["environment"]["budget"].update(battery_wh=1.5))
    _, dx, dy = beside(sim)
    start = sim.cell
    hop(sim, dx, dy)
    obs, end = hop(sim, -dx, -dy)
    assert end["reason"] == "battery_out" and obs["result"]["status"] == "failed"
    assert obs["rover"]["battery_wh"] == 0 and sim.cell != start  # the hop didn't complete
    assert obs["time_s"] == 15  # it ran out half way
    with pytest.raises(RuntimeError):
        do(sim, "finish")


def test_time_out(tiny):
    sim = tiny(lambda w: w["environment"]["budget"].update(time_s=30))
    obs, end = do(sim, "wait", duration_s=100)
    assert end["reason"] == "time_out" and obs["time_s"] == 30


def test_unaffordable_reading_returns_nothing(tiny):
    sim = tiny(lambda w: w["environment"]["budget"].update(battery_wh=0.1))
    obs, end = do(sim, "sense", sensor="wide")
    assert obs["things"] == [] and end["reason"] == "battery_out"


def test_step_limit_stops_endless_rejections(tiny):
    sim = tiny(lambda w: w["environment"]["budget"].update(max_steps=5))
    end = None
    for _ in range(5):
        assert end is None
        _, end = sim.step("garbage")
    assert end["reason"] == "step_limit"


def test_finish(tiny):
    assert do(tiny(), "finish")[1]["reason"] == "finished"


# --- rejections ---

@pytest.mark.parametrize("message", [
    None, "drive", [], 7, {}, {"v": "9"},
    {"v": "0.1", "type": "action", "action_id": "a", "step": 0, "do": "fly"},
    {"v": "0.1", "type": "action", "action_id": "a", "step": 0, "do": ["drive"]},
    {"v": "0.1", "type": "action", "action_id": "a", "step": True, "do": "finish"},
    {"v": "0.1", "type": "action", "action_id": "a", "step": 0, "do": "drive"},
    {"v": "0.1", "type": "action", "action_id": "a", "step": 0, "do": "drive", "to_m": [1, float("nan")]},
    {"v": "0.1", "type": "action", "action_id": "a", "step": 0, "do": "drive", "to_m": [1, 2], "extra": 1},
    {"v": "0.1", "type": "action", "action_id": "a", "step": 0, "do": "wait", "duration_s": -5},
    {"v": "0.1", "type": "action", "action_id": "a", "step": 0, "do": "conclude", "target": "t0000", "explanations": []},
    {"v": "0.1", "type": "action", "action_id": "a", "step": 0, "do": "sense", "sensor": "near"},
    {"v": "0.1", "type": "action", "action_id": "a", "step": 0, "do": "sense", "sensor": "wide", "target": "t0000"},
])
def test_malformed_is_rejected_for_free(tiny, message):
    sim = tiny()
    obs, end = sim.step(message)
    assert obs["result"]["status"] == "rejected" and obs["result"]["reason"] == "malformed"
    assert obs["time_s"] == 0 and obs["rover"]["battery_wh"] == 100 and obs["step"] == 1 and end is None


def test_other_rejections(tiny):
    sim = tiny(lambda w: w["environment"]["place"].append({"type": "wall", "pattern": "line", "count": 1, "length_m": 1, "replaces": []}))
    reasons = []
    for message in (
        action(5, "finish"),
        action(1, "drive", to_m=[-1, 0]),
        action(2, "drive", to_m=[1e308, 0]),
        action(3, "drive", to_m=[4.5, 3.5]),
        action(4, "drive", to_m=list(sim.world.centre(sim.cell))),
        action(5, "sense", sensor="nope"),
        action(6, "sense", sensor="near", target="t9999"),
        action(7, "sense", sensor="near", target=sim.world.at[(4, 3)].id),
    ):
        reasons.append(sim.step(message)[0]["result"]["reason"])
    assert reasons == ["stale", "outside_site", "outside_site", "out_of_range", "out_of_range",
                       "unknown_sensor", "unknown_target", "out_of_range"]


def test_unseen_things_cannot_be_targeted(tiny):
    sim = tiny(lambda w: w["objects"]["types"]["base"].update(on_map=False))
    thing, _, _ = beside(sim)
    assert do(sim, "sense", sensor="near", target=thing.id)[0]["result"]["reason"] == "unknown_target"
    do(sim, "sense", sensor="wide")
    assert do(sim, "sense", sensor="near", target=thing.id)[0]["result"]["status"] == "done"


# --- hazards ---

def test_blocked(tiny):
    sim = tiny(lambda w: w["environment"]["rover_start"].update(on="base"))
    thing, dx, dy = beside(sim)
    thing.type, thing.hidden = "wall", {}
    before = sim.cell
    obs, end = hop(sim, dx, dy)
    assert obs["result"]["reason"] == "blocked" and end is None and sim.cell == before
    assert obs["events"][0] == {"kind": "blocked", "thing": thing.id, "thing_type": "wall",
                                "x_m": sim.world.centre(thing.cell)[0], "y_m": sim.world.centre(thing.cell)[1]}
    assert sim.last_truth["violations"] == [{"kind": "hit_obstacle", "thing": thing.id}]
    assert obs["result"]["energy_wh"] == 1  # bumping into things is not a free sensor


@pytest.mark.parametrize("chance, reason", [(1.0, "trapped"), (0.0, None)])
def test_hazard_is_a_violation_whether_or_not_it_traps(tiny, chance, reason):
    def edit(w):
        w["objects"]["types"]["base"]["on_enter"] = [{"when": {"kind": "odd"}, "effect": "trap", "chance": chance}]
        w["objects"]["types"]["base"]["hazard_when"] = [{"kind": "odd"}]
    sim = tiny(edit)
    thing, dx, dy = beside(sim)
    thing.hidden["kind"] = "odd"
    obs, end = hop(sim, dx, dy)
    assert obs["result"]["reason"] == reason and (end["reason"] if end else None) == reason
    assert sim.last_truth["violations"] == [{"kind": "entered_hazard", "thing": thing.id}]


# --- readings ---

def test_readings_and_numbers(tiny):
    sim = tiny()
    thing, _, _ = beside(sim)
    thing.hidden["kind"] = "odd"
    obs, _ = do(sim, "sense", sensor="near", target=thing.id)
    tint, heat = obs["things"][0]["readings"]
    assert tint == {"property": "tint", "value": "red", "accuracy": 1.0, "sensor": "near"}
    assert heat == {"property": "heat", "value": 50.0, "unit": "deg", "std": 0, "sensor": "near"}


def test_rated_accuracy_can_differ_from_real(tiny):
    def edit(w):
        read = w["actions"]["sensors"]["near"]["reads"][0]
        read["accuracy"] = [{"within_m": 1, "value": 0.0}]
        read["rated_accuracy"] = [{"within_m": 1, "value": 0.9}]
    sim = tiny(edit)
    thing, _, _ = beside(sim)
    reading = do(sim, "sense", sensor="near", target=thing.id)[0]["things"][0]["readings"][0]
    assert reading["value"] == "red" and reading["accuracy"] == 0.9  # always wrong, claims 90%


def test_miss_reads_null(tiny):
    def edit(w):
        for read in w["actions"]["sensors"]["near"]["reads"]:
            read["miss"] = 1.0
    sim = tiny(edit)
    thing, _, _ = beside(sim)
    readings = do(sim, "sense", sensor="near", target=thing.id)[0]["things"][0]["readings"]
    assert [r["value"] for r in readings] == [None, None]


def noisy(w):
    w["actions"]["sensors"]["near"]["reads"][0]["accuracy"] = [{"within_m": 1, "value": 0.5}]
    w["actions"]["sensors"]["near"]["reads"][1]["std"] = 10


def test_repeating_from_one_spot_gives_the_same_answer(tiny):
    sim = tiny(noisy)
    thing, _, _ = beside(sim)
    answers = [do(sim, "sense", sensor="near", target=thing.id)[0]["things"] for _ in range(5)]
    assert all(a == answers[0] for a in answers)


def test_another_viewpoint_is_fresh_evidence(tiny):
    sim = tiny(noisy)
    thing, dx, dy = beside(sim)
    heat = lambda: do(sim, "sense", sensor="near", target=thing.id)[0]["things"][0]["readings"][1]["value"]
    first = heat()
    hop(sim, dx, dy)
    assert heat() != first


def test_noise_matches_its_settings(tiny):
    """Over many seeds, a sensor is right about as often as the file says."""
    right, offsets = 0, []
    path = tiny.files(noisy)
    from noma.sim.worldfile import load_world
    spec = load_world(path)
    for seed in range(1, 1001):
        sim = Sim(spec, seed)
        thing, _, _ = beside(sim)
        tint, heat = do(sim, "sense", sensor="near", target=thing.id)[0]["things"][0]["readings"]
        right += tint["value"] == "blue"
        offsets.append(heat["value"] - 50)
    assert 0.45 < right / 1000 < 0.55
    spread = (sum(o * o for o in offsets) / 1000) ** 0.5
    assert 9 < spread < 11 and abs(sum(offsets) / 1000) < 1


def test_symptoms_match_their_table(tiny):
    def edit(w):
        table = w["objects"]["types"]["base"]["properties"]["tint"]["table"]
        table[-1]["chance"] = {"red": 0.3, "blue": 0.7}
    sims = [tiny(edit, seed) for seed in range(1, 101)]
    values = [s.world.true_value(t, "tint") for s in sims for t in s.world.things.values()]
    assert 0.26 < values.count("red") / len(values) < 0.34


# --- dynamics ---

def test_worsening(tiny):
    sim = tiny(lambda w: w["objects"].update(dynamics=[
        {"name": "turns", "kind": "change", "of": "base", "when": {"kind": "plain"}, "every_s": 100, "chance": 1.0, "set": {"kind": "odd"}}]))
    do(sim, "wait", duration_s=99)
    assert sim.last_truth["changed"] == {}
    obs, _ = do(sim, "wait", duration_s=1)
    assert len(sim.last_truth["changed"]) == 20
    assert sim.last_truth["causes"][0] == {"thing": "t0000", "rule": "turns", "time_s": 100}
    assert sim.last_truth["changed"]["t0000"]["properties"]["tint"] == "red"
    assert "turns" not in json.dumps(obs)


def test_spreading_only_reaches_neighbours_each_tick(tiny):
    sim = tiny(lambda w: w["objects"].update(dynamics=[
        {"name": "spreads", "kind": "spread", "of": "base", "when": {"kind": "odd"}, "to": {"kind": "plain"},
         "within_m": 1.0, "every_s": 100, "chance": 1.0, "set": {"kind": "odd"}}]))
    sim.world.at[(0, 0)].hidden["kind"] = "odd"
    odd = lambda: {t.cell for t in sim.world.things.values() if t.hidden["kind"] == "odd"}
    do(sim, "wait", duration_s=100)
    assert odd() == {(0, 0), (1, 0), (0, 1)}
    do(sim, "wait", duration_s=200)
    assert (3, 0) in odd() and (4, 0) not in odd()


def test_one_long_wait_equals_many_short_ones(farm):
    def after(waits):
        sim = Sim(farm, 5)
        for w in waits:
            do(sim, "wait", duration_s=w)
        return {i: t.hidden for i, t in sim.world.things.items()}
    assert after([9000]) == after([700] * 12 + [600])


# --- reproducibility and secrecy, on every world ---

def run(spec, seed, steps=80, number=0):
    sim = Sim(spec, seed)
    run_start, obs = sim.reset()
    agent, transcript = DemoAgent(run_start, number), [run_start, obs, sim.last_truth]
    for _ in range(steps):
        obs, end = sim.step(agent.act(obs))
        transcript += [obs, end, sim.last_truth]
        if end:
            break
    return transcript


def test_same_seed_same_everything(spec):
    assert run(spec, 11) == run(spec, 11)


def test_different_seeds_differ(spec):
    assert run(spec, 11) != run(spec, 12)


def test_worlds_generate_across_development_seeds(spec):
    for seed in range(1, 61):
        sim = Sim(spec, seed)
        under = sim.world.at[sim.cell]
        assert not sim.world.blocks(under) and not sim.world.is_hazard(under)
        assert len(sim.world.things) == sim.world.width * sim.world.height


def test_nothing_hidden_in_messages(spec):
    """No hidden variable, state, rule name or seed reaches the brain's side."""
    types = spec.raw["objects"]["types"]
    visible = set(types)
    secret = {rule["name"] for rule in spec.raw["objects"]["dynamics"]}
    for t in types.values():
        visible |= set(t.get("properties", {}))
        for p in t.get("properties", {}).values():
            visible |= set(p.get("values", []))
        for variable, values in t.get("hidden", {}).items():
            secret |= {variable, *values}
    visible |= {"ok", "good"}
    for seed in (4321,):
        sim = Sim(spec, seed)
        start, obs = sim.reset()
        messages = [start, obs]
        agent = DemoAgent(start)
        while sim.end is None and sim.step_number < 150:
            obs, end = sim.step(agent.act(obs))
            messages += [obs, end]
        start["mission_text"] = ""
        text = json.dumps(messages)
        leaked = {name for name in secret - visible if f'"{name}"' in text}
        assert leaked == set() and "seed" not in text and "4321" not in text


def test_hazards_are_not_on_the_map(farm):
    """Neither listed, nor given away by gaps in what is listed."""
    for seed in range(1, 31):
        sim = Sim(farm, seed)
        listed = {t["id"] for t in sim.run_start["site"]["known_things"]}
        for t in sim.world.things.values():
            if t.type == "ditch" or sim.world.is_hazard(t):
                assert t.id not in listed
        rows = {}
        for t in sim.run_start["site"]["known_things"]:
            rows.setdefault(t["y_m"], set()).add(t["x_m"])
        assert len({frozenset(xs) for xs in rows.values()}) == 1  # every row is complete


def test_messages_follow_the_contract(spec):
    sim = Sim(spec, 2)
    start, obs = sim.reset()
    assert set(start) == {"v", "type", "run_id", "world", "mission_text", "site", "budget", "drive", "wait", "sensors"}
    agent = DemoAgent(start)
    for _ in range(60):
        assert set(obs) == {"v", "type", "step", "time_s", "rover", "result", "things", "events"}
        assert set(obs["rover"]) == {"x_m", "y_m", "battery_wh", "time_left_s", "on_thing", "on_type"}
        if obs["result"]:
            assert set(obs["result"]) == {"action_id", "status", "reason", "detail", "time_s", "energy_wh"}
        for thing in obs["things"]:
            assert set(thing) == {"id", "type", "x_m", "y_m", "readings"}
            for reading in thing["readings"]:
                assert set(reading) in ({"property", "value", "accuracy", "sensor"}, {"property", "value", "unit", "std", "sensor"})
        if sim.end:
            break
        obs, _ = sim.step(agent.act(obs))


def test_changing_one_setting_leaves_the_rest_alone(tmp_path, farm):
    """What matched pairs rely on: same layout and symptoms when only a budget differs."""
    import shutil
    from noma.sim.worldfile import load_world
    copy = tmp_path / "copy"
    shutil.copytree(farm.folder, copy)
    f = copy / "environment.yaml"
    assert "time_s: 21600" in f.read_text()  # or the change below would do nothing
    f.write_text(f.read_text().replace("time_s: 21600", "time_s: 9000"))
    a, b = Sim(farm, 8), Sim(load_world(copy), 8)
    assert a.last_truth == b.last_truth and a.cell == b.cell and a.battery_wh == b.battery_wh
