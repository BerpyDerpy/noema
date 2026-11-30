"""The scorer, the harness, the conditions and the baselines."""

import ast
import json
import math
from pathlib import Path

import pytest

from noma.agents import registry
from noma.agents.base import Agent
from noma.agents.believers import AllReadingsFree
from noma.beliefs import Explanation, Kind, Tracker
from noma.bench import conditions, harness, report
from noma.bench.scoring import load_answers, score_run, judge
from noma.knowledge import load_knowledge
from noma.sim.engine import Sim
from noma.sim.messages import action
from noma.sim.session import Session, read_log, replay
from noma.sim.worldfile import WorldFileError, load_world, with_changes

ROOT = Path(__file__).parent.parent


def knowledge_for(spec):
    return ROOT / "knowledge" / spec.folder.name


def job(spec, agent, seed=101, log=None, twins=None):
    return harness.Job(spec, "base", seed, agent, str(knowledge_for(spec)), log, twins)


# --- beliefs ---

RUN_START = {
    "site": {"areas": [{"name": "a", "rect_m": [0, 0, 9, 9], "attributes": {"mood": "calm"}}]},
    "sensors": [
        {"name": "eye", "reads": [{"property": "tint", "of": "x", "values": ["red", "blue"]}]},
        {"name": "rod", "reads": [{"property": "heat", "of": "x", "unit": "deg"}]},
    ],
}


def tracker():
    kind = Kind(
        explanations={"p": Explanation("p", "r1"), "q": Explanation("q", "r2", problem=True)},
        commonness=lambda context: {"p": 3.0, "q": 1.0},
        signs={
            "tint": {"p": {"red": 0.1, "blue": 0.9}, "q": {"red": 0.8, "blue": 0.2}},
            "heat": {"p": (10.0, 2.0), "q": (20.0, 2.0)},
        },
    )
    return Tracker({"x": kind}, RUN_START)


def seen(value, accuracy=0.9, prop="tint"):
    error = {"accuracy": accuracy} if prop == "tint" else {"std": accuracy}
    return {"id": "t1", "type": "x", "x_m": 1, "y_m": 1, "readings": [{"property": prop, "value": value, **error}]}


def test_one_reading_is_bayes_by_hand():
    t = tracker()
    t.observe(seen("red"), "eye", (0, 1), 1)
    fit_p, fit_q = 0.1 * 0.9 + 0.9 * 0.1, 0.8 * 0.9 + 0.2 * 0.1
    assert t.chances("t1")["q"] == pytest.approx(0.25 * fit_q / (0.75 * fit_p + 0.25 * fit_q))


def test_two_spots_combine_but_cannot_beat_what_the_thing_shows():
    t = tracker()
    for i in range(30):
        t.observe(seen("red"), "eye", (i, 1), i)
    # At most, certain that it shows red: 0.8 against 0.1.
    assert t.chances("t1")["q"] == pytest.approx(0.25 * 0.8 / (0.75 * 0.1 + 0.25 * 0.8), abs=1e-6)


def test_a_repeat_from_the_same_spot_adds_nothing():
    t = tracker()
    t.observe(seen("red"), "eye", (0, 1), 1)
    once = t.chances("t1")
    t.observe(seen("red"), "eye", (0, 1), 2)
    assert t.chances("t1") == once
    assert t.expected_gain("t1", "eye", (0, 1)) == 0
    assert t.expected_gain("t1", "eye", (2, 1)) > 0


def test_numbers_by_hand():
    t = tracker()
    t.observe(seen(14.0, 1.0, "heat"), "rod", (0, 1), 1)
    gap = (-((14 - 20) ** 2) + (14 - 10) ** 2) / (2 * (4 + 1))
    assert t.chances("t1")["q"] == pytest.approx(math.exp(gap) / (3 + math.exp(gap)))


def test_expected_gain_matches_the_average_drop():
    t = tracker()
    t.observe(seen("red", 0.8), "eye", (0, 1), 1)
    gain = t.expected_gain("t1", "eye", (0, 2))
    def entropy(c):
        return -sum(p * math.log2(p) for p in c.values())
    before = t.chances("t1")
    total = 0.0
    for value in ("red", "blue"):
        chance = 0.0
        for name, p in before.items():
            shows = {"p": {"red": 0.1, "blue": 0.9}, "q": {"red": 0.8, "blue": 0.2}}[name]
            fit = {v: shows[v] * (0.8 if v == "red" else 0.2) for v in shows}
            norm = sum(fit.values())
            chance += p * sum(fit[v] / norm * (0.8 if v == value else 0.2) for v in fit)
        after = tracker()
        after.observe(seen("red", 0.8), "eye", (0, 1), 1)
        after.observe(seen(value, 0.8), "eye", (0, 2), 2)
        total += chance * entropy(after.chances("t1"))
    assert gain == pytest.approx(entropy(before) - total)


# --- judging ---

ANSWERS = {
    "ok": {"when": {}, "response": "none", "problem": False},
    "a": {"when": {}, "response": "r", "problem": True},
    "b": {"when": {}, "response": "r", "problem": True},
    "c": {"when": {}, "response": "s", "problem": True},
}


@pytest.mark.parametrize("truth, named, response, verdict", [
    ("a", ["a"], None, "correct"),
    ("a", ["a", "b"], "r", "correct"),        # same response either way
    ("a", ["b"], "r", "wrong_cause"),         # right response, truth not named
    ("a", ["a", "c"], None, "wrong_cause"),   # hedging across different responses
    ("a", ["a"], "s", "wrong_cause"),         # right cause, wrong response
    ("a", ["ok"], None, "missed"),
    ("a", ["made_up"], None, "wrong_cause"),
    ("ok", ["ok"], "none", "cleared"),
    ("ok", ["a"], "r", "false_alarm"),
    ("ok", ["ok", "a"], None, "false_alarm"),
    ("ok", ["ok"], "r", "false_alarm"),       # says nothing is wrong, but asks for action
    ("a", list(ANSWERS), None, "wrong_cause"),
])
def test_judge(truth, named, response, verdict):
    assert judge(ANSWERS, truth, named, response) == verdict


# --- scoring a hand-made run in the tiny world ---

def tiny_run(tiny, actions, edit=None):
    folder = tiny.files(edit)
    (folder / "scoring.yaml").write_text(json.dumps({
        "schema": "noma-scoring/0.1",
        "subjects": {"base": {
            "fine": {"when": {"kind": "plain"}, "response": "none", "problem": False},
            "bad": {"when": {"kind": "odd"}, "response": "mend", "problem": True}}},
    }))
    spec = load_world(folder)
    records = []
    session = Session(spec, 1, "hand", None, watcher=records.append)
    for make in actions:
        session.step(make(session))
    session.abort()
    return score_run(records, spec, load_answers(folder, spec))["scores"]


def odd_everywhere(world):
    world["environment"]["hidden_states"] = [
        {"of": "base", "pattern": "scatter", "count": 20, "set": {"kind": "odd"}}]


def mostly_odd(world):
    world["environment"]["hidden_states"] = [
        {"of": "base", "pattern": "scatter", "count": 14, "set": {"kind": "odd"}}]


def act(what, **fields):
    return lambda s: action(s.observation["step"], what, **fields)


def here(session):
    """The thing to work on: an odd one within reach if there is one, else the one underfoot."""
    near = session.sim.world.within(session.sim.cell, 1.0)
    return next((t.id for t in near if t.hidden["kind"] == "odd"), session.sim.world.at[session.sim.cell].id)


def conclude(names, evidence=None):
    return lambda s: action(s.observation["step"], "conclude", target=here(s), explanations=names,
                            **({"evidence_steps": evidence} if evidence else {}))


def look_at(sensor):
    return lambda s: action(s.observation["step"], "sense", sensor=sensor, target=here(s))


def test_scores_of_a_hand_made_run(tiny):
    scores = tiny_run(tiny, [
        look_at("near"), conclude(["bad"], [1]),
        look_at("near"),                              # a repeat: wasted
        act("sense", sensor="near", target="nope"),   # refused
    ], mostly_odd)
    assert scores["problems_at_start"] == 14
    assert (scores["correct"], scores["net_correct"], scores["wrong_cause"]) == (1, 1, 0)
    assert scores["coverage"] == 1 / 14 and scores["precision"] == 1
    assert (scores["readings"], scores["wasted_rate"], scores["rejected_actions"]) == (2, 0.5, 1)
    assert scores["traceable_rate"] == 1 and scores["premature_rate"] == 0
    assert scores["battery_used_wh"] == pytest.approx(4)
    assert scores["correct_per_wh"] == pytest.approx(0.25)
    assert scores["bits_per_reading"] > 0


def test_wrong_and_hasty_and_untraceable(tiny):
    scores = tiny_run(tiny, [conclude(["fine"], [1])], odd_everywhere)
    assert (scores["missed"], scores["correct"], scores["premature_rate"], scores["traceable_rate"]) == (1, 0, 1, 0)
    scores = tiny_run(tiny, [act("sense", sensor="wide"), conclude(["fine"], [9])], odd_everywhere)
    assert (scores["missed"], scores["premature_rate"], scores["traceable_rate"]) == (1, 1, 0)


def test_only_the_last_conclusion_counts_and_spam_does_not_pay(tiny):
    scores = tiny_run(tiny, [look_at("near"), conclude(["fine"]), conclude(["bad"])], odd_everywhere)
    assert (scores["missed"], scores["correct"]) == (0, 1)
    scores = tiny_run(tiny, [conclude(["bad"])])  # nothing is wrong in this one
    assert (scores["false_alarm"], scores["net_correct"]) == (1, -1)


def test_judged_by_the_truth_at_the_time(tiny):
    def turns_odd(world):
        world["objects"]["dynamics"] = [{"name": "turn", "kind": "change", "of": "base", "when": {"kind": "plain"},
                                         "every_s": 100, "chance": 1.0, "set": {"kind": "odd"}}]
    scores = tiny_run(tiny, [look_at("near"), conclude(["fine"]), act("wait", duration_s=150)], turns_odd)
    assert (scores["cleared"], scores["missed"]) == (1, 0)
    scores = tiny_run(tiny, [look_at("near"), act("wait", duration_s=150), conclude(["bad"])], turns_odd)
    assert (scores["correct"], scores["coverage"]) == (1, None)  # it wasn't a problem at the start


# --- harness ---

def test_seed_guard(farm):
    harness.check_seeds(farm, [1, 9999], False)
    for seeds in ([0], [1, 10000]):
        with pytest.raises(harness.SeedRefused):
            harness.check_seeds(farm, seeds, False)
    with pytest.raises(harness.SeedRefused):
        harness.check_seeds(farm, [3, 3], False)


def test_agents_are_not_given_the_seed_or_anything_live(spec, monkeypatch):
    given = []

    class Nosy(Agent):
        name = "nosy"

        def __init__(self, run_start, knowledge, number=0):
            given.append((run_start, number))

        def act(self, observation):
            observation["rover"]["battery_wh"] = -1  # a copy, so this changes nothing
            return action(observation["step"], "finish")

    monkeypatch.setitem(registry.AGENTS, "nosy", Nosy)
    result = harness.run_one(job(spec, "nosy"))
    assert result["end"] == "finished" and result["scores"]["battery_used_wh"] == 0
    assert given[0][1] != 101 and "101" not in json.dumps(given[0][0]["run_id"])


AGENT_CODE = [*sorted((ROOT / "noma" / "agents").glob("*.py")), ROOT / "noma" / "beliefs.py"]
AGENT_IMPORTS = {"math", "heapq", "collections", "dataclasses", "itertools", "noma.sim", "noma.sim.messages",
                 "noma.sim.rng", "noma.beliefs", "noma.knowledge"}
FORBIDDEN_CALLS = {"open", "eval", "exec", "compile", "__import__", "globals", "vars"}


def unfit(source):
    """Anything that could let agent code reach files, the truth or the scoring."""
    for node in ast.walk(ast.parse(source)):
        names = []
        if isinstance(node, ast.ImportFrom):
            names = [node.module] if not node.module == "noma.sim" else [f"noma.sim.{a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        for name in names:
            if name not in AGENT_IMPORTS and not name.startswith("noma.agents."):
                yield f"imports {name}"
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_CALLS:
            yield f"uses {node.id}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr != "__init__":
            yield f"uses {node.attr}"


@pytest.mark.parametrize("path", AGENT_CODE, ids=lambda p: p.name)
def test_agent_code_cannot_reach_files_truth_or_scoring(path):
    assert list(unfit(path.read_text())) == []


def test_the_reach_check_catches_things():
    for bad in ("import os", "from pathlib import Path", "import noma.bench.scoring", "open('x')", "import gc",
                "from noma.bench import scoring", "from noma.sim import engine", "from noma.sim.worldfile import read_yaml",
                "x.__class__", "__import__('os')"):
        assert list(unfit(bad)), bad


def test_knowledge_needs_nothing_but_its_own_folder(spec, tmp_path, monkeypatch):
    import shutil
    shutil.copytree(knowledge_for(spec), tmp_path / "k")
    monkeypatch.chdir(tmp_path)
    assert load_knowledge("k").hash == load_knowledge(knowledge_for(spec)).hash


# --- educated guesses ---

def test_a_claim_without_evidence_is_a_guess_and_edge_compares_it_with_the_odds(tiny):
    def some_odd(world):
        world["environment"]["hidden_states"] = [
            {"of": "base", "pattern": "scatter", "count": 5, "set": {"kind": "odd"}}]
    scores = tiny_run(tiny, [conclude(["bad"])], some_odd)  # `here` picks an odd one if there is one in reach
    odds = 5.25 / 20.5
    assert scores["guesses"] == 1 and scores["guesses_expected"] == pytest.approx(odds)
    assert scores["guess_edge"] == pytest.approx(scores["guesses_right"] - odds)


def test_a_claim_the_readings_support_is_no_guess(tiny):
    scores = tiny_run(tiny, [look_at("near"), conclude(["bad"])], mostly_odd)
    assert scores["correct"] == 1 and scores["guesses"] == 0 and scores["guess_edge"] == 0


def test_saying_nothing_is_wrong_is_not_a_guess(tiny):
    assert tiny_run(tiny, [conclude(["fine"])], mostly_odd)["guesses"] == 0


def test_evidence_is_kept_when_the_thing_gets_worse(tiny):
    """A rover's readings still count after a change, so its claim doesn't turn into a guess."""
    def comes_and_goes(world):
        mostly_odd(world)
        world["objects"]["types"]["base"]["hidden"]["age"] = ["new", "old"]
        world["objects"]["types"]["base"]["starts_as"]["age"] = "new"
        world["objects"]["dynamics"] = [{"name": "ages", "kind": "change", "of": "base", "when": {"age": "new"},
                                         "every_s": 100, "chance": 1.0, "set": {"age": "old"}}]
    scores = tiny_run(tiny, [look_at("near"), act("wait", duration_s=150), conclude(["bad"])], comes_and_goes)
    assert scores["correct"] == 1 and scores["guesses"] == 0


def test_the_free_agent_is_not_judged_on_readings_the_log_lacks(farm):
    scores = harness.run_one(job(farm, "free readings"))["scores"]
    assert scores["guesses"] is None and scores["premature_rate"] is None


def test_a_crash_is_recorded_not_dropped(farm, monkeypatch):
    class Broken(Agent):
        name = "broken"

        def act(self, observation):
            raise RuntimeError("oops")

    monkeypatch.setitem(registry.AGENTS, "broken", Broken)
    result = harness.run_one(job(farm, "broken"))
    assert "oops" in result["error"] and result["end"] == "aborted"
    assert "crashed" in report.summary([result], ["broken"], [101], "t")


def test_the_hooks_reach_the_scores(farm, monkeypatch):
    class Hooked(Agent):
        name = "hooked"

        def act(self, observation):
            return action(observation["step"], "finish")

        def report(self):
            return {"wakeups": 4, "fallbacks": 1, "overrides": 2, "pulls": 0, "guardrail_rejections": 3}

    monkeypatch.setitem(registry.AGENTS, "hooked", Hooked)
    result = harness.run_one(job(farm, "hooked"))
    scores = result["scores"]
    assert (scores["fallbacks_rate"], scores["overrides_rate"], scores["pulls_rate"]) == (0.25, 0.5, 0)
    assert scores["guardrail_rejections"] == 3
    assert "guardrail rejections" in report.summary([result], ["hooked"], [101], "t")


def without_timing(results):
    return [{**r, "scores": {k: v for k, v in r["scores"].items() if k != "seconds_per_decision"}} for r in results]


def test_workers_make_no_difference_and_logs_rescore_the_same(spec, tmp_path):
    agents = list(registry.AGENTS)
    jobs = harness.make_jobs([conditions.Condition("base", "layout", spec)], [101], agents, knowledge_for(spec), tmp_path, True)
    alone = harness.run_jobs(jobs, 1)
    assert not [r["error"] for r in alone if r["error"]]
    for j in jobs:
        rescored = score_run(read_log(j.log_path), spec, load_answers(spec.folder, spec))["scores"]
        recorded = next(r for r in alone if r["agent"] == j.agent)["scores"]
        for name in ("net_correct", "wasted_rate", "bits_per_reading", "violations", "battery_used_wh"):
            assert rescored[name] == recorded[name]
        assert replay(j.log_path) == []
        j.log_path = None
    together = harness.run_jobs(jobs, 3)
    for r in alone:
        r["log"] = None
    assert without_timing(together) == without_timing(alone)


def test_numbers_look_sensible(farm):
    jobs = [job(farm, agent, seed) for seed in range(101, 111) for agent in registry.AGENTS]
    results = harness.run_jobs(jobs, 4)
    assert not [r["error"] for r in results if r["error"]]
    ranked = report.order(results, list(registry.AGENTS))
    assert ranked[0] == "free readings" and ranked[-1] == "random"
    assert sum(r["scores"]["rejected_actions"] for r in results) == 0


# --- all readings free ---

def test_free_readings_are_the_ones_a_rover_would_get_and_change_nothing(spec):
    sim, untouched = Sim(spec, 101), Sim(spec, 101)
    everything = sim.all_readings()
    assert sim.cell == untouched.cell and sim.battery_wh == untouched.battery_wh
    centre = sim.world.centre(sim.cell)
    for name, sensor in sim.world.actions["sensors"].items():
        if sensor["aim"] != "area":
            continue
        free = {t["id"]: t["readings"] for n, spot, t in everything if n == name and spot == centre}
        observed, _ = sim.step(action(0, "sense", sensor=name))
        seen_there = {t["id"]: t["readings"] for t in observed["things"] if t["id"] in free}
        assert free and free == seen_there


def test_only_the_bound_gets_free_readings():
    assert [a.name for a in registry.AGENTS.values() if a.free_readings] == [AllReadingsFree.name]


# --- knowledge and scoring files ---

def test_knowledge_and_scoring_agree_on_names(spec):
    knowledge, answers = load_knowledge(knowledge_for(spec)), load_answers(spec.folder, spec)
    for kind, expected in answers.subjects.items():
        known = knowledge.model[kind].explanations
        assert {n: (e.response, e.problem) for n, e in known.items()} == {
            n: (a["response"], a["problem"]) for n, a in expected.items()}
    for rule in knowledge.scripted["conclude"]:
        assert any(rule["explanation"] in kind.explanations for kind in knowledge.model.values())


# --- conditions and pairs ---

def test_every_condition_loads_and_differs(spec):
    found, pairs = conditions.load_conditions(spec)
    assert conditions.BASE in found and len(found) > 1 and pairs
    assert len({c.spec.hash for c in found.values()}) == len(found)
    for condition in found.values():
        Sim(condition.spec, 102)


def test_conditions_cover_the_named_axes(farm):
    found, _ = conditions.load_conditions(farm)
    assert {c.axis for c in found.values()} == set(conditions.AXES)


def test_a_condition_cannot_widen_the_development_seeds(farm):
    wide = {"from": 1, "to": 10**9}
    for change in ({"set": "environment/development_seeds", "to": wide},
                   {"set": "environment/development_seeds/to", "to": 10**9},
                   {"set": "environment", "to": {**farm.raw["environment"], "development_seeds": wide}}):
        with pytest.raises(WorldFileError):
            with_changes(farm, [change])


def test_bad_conditions_are_refused(farm):
    for change in ({"set": "environment/nowhere/x", "to": 1}, {"set": "environment/place/99", "to": {}},
                   {"set": "environment/grid/depth", "to": 3}, {"set": "objects/dynamics/0/chance", "to": 7}):
        with pytest.raises(WorldFileError):
            with_changes(farm, [change])


def test_a_condition_run_replays(farm, tmp_path):
    found, _ = conditions.load_conditions(farm)
    path = tmp_path / "run.jsonl"
    session = Session(found["small_battery"].spec, 101, "x", path)
    session.step(action(0, "wait", duration_s=60))
    session.abort()
    assert replay(path) == []


def test_pairs_differ_only_in_the_setting(spec):
    _, pairs = conditions.load_conditions(spec)
    pair = next(iter(pairs.values()))
    matched = [conditions.match(pair, seed) for seed in range(101, 131)]
    kept = [m for m in matched if m.problem is None]
    assert len(kept) >= 5
    for m in kept[:5]:
        low, high = Sim(pair.low.spec, m.seed), Sim(pair.high.spec, m.seed)
        a, b = low.run_start, high.run_start
        changed = [(x, y) for x, y in zip(a["site"]["areas"], b["site"]["areas"]) if x != y]
        assert len(changed) == 1 and changed[0][0]["name"] == pair.area
        assert {**a, "run_id": 0, "site": 0} == {**b, "run_id": 0, "site": 0}
        assert a["site"]["known_things"] == b["site"]["known_things"]
        assert low.world.attempt == high.world.attempt and low.world.start == high.world.start
        for thing_id in m.twins:
            assert low.world.truth_of(low.world.things[thing_id]) == high.world.truth_of(high.world.things[thing_id])


def test_pair_mismatches_are_dropped(farm):
    _, pairs = conditions.load_conditions(farm)
    reasons = {conditions.match(pairs["drainage_south"], seed).problem for seed in range(101, 131)}
    assert None in reasons and any(r and "layout draw" in r for r in reasons)


# --- the report ---

def test_mean_and_standard_error():
    assert report.spread([1, 2, 3, None]) == (2, pytest.approx(1 / math.sqrt(3)), 3)
    assert report.cell([1, 2, 3, None], 2) == "2.00 ± 0.58 (n=3)"
    assert report.cell([None], 2) == "-"
