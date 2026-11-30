"""Score one finished run from its log records and the true world.

Everything here may look at the truth; nothing here is ever given to an agent.

Two ways of judging are used:
- conclusions are judged against the hidden truth at the moment they were made;
- readings are judged by a yardstick: exact arithmetic on the world's true symptom tables.
  The yardstick doesn't use any agent's knowledge base, so it treats all agents alike.
"""

import hashlib
import math
from collections import Counter
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

from noma.beliefs import Explanation, Kind, Tracker
from noma.sim.worldfile import WorldSpec, _fail, _keys, read_yaml

SCHEMA = "noma-scoring/0.1"
SCORER_VERSION = "0.2.0"
SETTLED = 0.95  # the yardstick calls a thing settled when one response is this likely
GUESS_BELOW = 0.50  # a claim the readings alone make less likely than this is a guess
SETTLED_SAFE = 0.99  # the same for things that may be hazards: a 1-in-20 risk is still worth checking


@dataclass
class Answers:
    """What counts as right: type -> answer name -> {when, response, problem}."""

    subjects: dict[str, dict[str, dict]]
    hash: str

    def true_answer(self, type_name: str, hidden: dict) -> str | None:
        for name, answer in self.subjects.get(type_name, {}).items():
            if all(hidden.get(k) == v for k, v in answer["when"].items()):
                return name
        return None


def load_answers(folder, spec: WorldSpec) -> Answers:
    path = Path(folder) / "scoring.yaml"
    data = read_yaml(path)
    _keys(data, ["schema", "subjects"])
    if data["schema"] != SCHEMA:
        _fail(data, f"schema must be {SCHEMA}")
    types = spec.raw["objects"]["types"]
    for type_name, answers in data["subjects"].items():
        if type_name not in types:
            _fail(data, f"unknown thing type '{type_name}'")
        hidden = types[type_name].get("hidden", {})
        for answer in answers.values():
            _keys(answer, ["when", "response", "problem"])
            for variable, value in answer["when"].items():
                if value not in hidden.get(variable, []):
                    _fail(answer, f"'{type_name}' has no state {variable}: {value}")
        if not any(a["problem"] for a in answers.values()):
            _fail(data, f"'{type_name}' has no answer that is a problem")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return Answers(data["subjects"], "sha256:" + digest)


# --- judging conclusions ------------------------------------------------------------


def judge(answers: dict[str, dict], truth: str, explanations: list[str], response) -> str:
    """One of: correct, wrong_cause, false_alarm, missed, cleared.

    A claim is right if the truth is among the explanations named and all of them call for
    the truth's response (the brief's done rule). A given response must match too.
    """
    named = [answers.get(name) for name in explanations]
    right_response = answers[truth]["response"]
    right = (
        truth in explanations
        and all(a is not None and a["response"] == right_response for a in named)
        and response in (None, right_response)
    )
    claims_problem = any(a is None or a["problem"] for a in named)
    if not claims_problem and response is not None:
        claims_problem = response not in {a["response"] for a in named}
    if answers[truth]["problem"]:
        return "correct" if right else "wrong_cause" if claims_problem else "missed"
    return "false_alarm" if claims_problem else "cleared"


def score_run(records, spec: WorldSpec, answers: Answers, report: dict | None = None, free_readings=False) -> dict:
    """`free_readings`: the agent was handed readings that aren't in the log, so what it had can't be judged."""
    header = records[0]
    steps = [r for r in records if r["log"] == "step"]
    end = next((r["run_end"] for r in records if r["log"] == "end"), None)
    start = header["run_start"]
    truth = {i: dict(t) for i, t in steps[0]["truth"]["full"].items()}

    def answer_for(thing_id):
        thing = truth.get(thing_id)
        return thing and answers.true_answer(thing["type"], thing["hidden"])

    def is_problem(thing_id):
        name = answer_for(thing_id)
        return bool(name) and answers.subjects[truth[thing_id]["type"]][name]["problem"]

    starting = {i for i in truth if is_problem(i)}
    yardstick = Yardstick(spec, header["seed"], answers, start, truth)
    verdicts: dict[str, dict] = {}  # thing -> verdict on its latest conclusion
    reads_of: dict[str, set] = {}  # thing -> sensors that gave a value
    readings = wasted = rejected = supported = claims_made = 0
    bits = sensing_wh = 0.0
    violations = Counter()

    for before, record in zip(steps, steps[1:]):
        action, observation, changes = record["action"], record["observation"], record["truth"]
        # A conclusion takes no time, so the truth just before and after it are the same.
        for thing_id, now in changes["changed"].items():
            truth[thing_id].update(now)
            yardstick.changed(thing_id)
            reads_of.pop(thing_id, None)
        violations.update(v["kind"] for v in changes["violations"])
        result = observation["result"]
        if result["status"] == "rejected":
            rejected += 1
            continue
        if action["do"] == "sense" and result["status"] == "done":
            readings += 1
            sensing_wh += result["energy_wh"]
            spot = (observation["rover"]["x_m"], observation["rover"]["y_m"])
            useless, gained = yardstick.take(observation["things"], action["sensor"], spot, record["step"], truth)
            wasted += useless
            bits += gained
            for thing in observation["things"]:
                if any(r["value"] is not None for r in thing["readings"]):
                    reads_of.setdefault(thing["id"], set()).add(action["sensor"])
        if action["do"] == "conclude":
            thing_id = action["target"]
            name = answer_for(thing_id)
            if name is None:
                continue  # not something this world asks about
            kind = truth[thing_id]["type"]
            verdict = judge(answers.subjects[kind], name, action["explanations"], action.get("response"))
            untried = yardstick.sensors_for(kind) - reads_of.get(thing_id, set())
            verdicts[thing_id] = {
                "verdict": verdict,
                "exact": action["explanations"] == [name],
                "short": bool(untried),
                "expected": yardstick.chance_right(thing_id, action["explanations"], action.get("response")),
            }
            claims_made += 1
            supported += _supported(action, steps, record["step"])

    count = Counter(v["verdict"] for v in verdicts.values())
    claims = count["correct"] + count["wrong_cause"] + count["false_alarm"]
    wrong = claims - count["correct"]
    closed = len(verdicts)
    # Closed too soon: got it wrong with an applicable sensor never tried on it.
    hasty = sum(1 for v in verdicts.values() if v["short"] and v["verdict"] not in ("correct", "cleared"))
    found = sum(1 for i, v in verdicts.items() if i in starting and v["verdict"] == "correct")
    # Educated guesses: claims that go beyond the readings. Guessing on the readings alone averages an
    # edge of zero over many seeds, however lucky one run is. A lasting edge has to come from elsewhere.
    guesses = [
        v for v in verdicts.values()
        if v["verdict"] in ("correct", "wrong_cause", "false_alarm") and v["expected"] < GUESS_BELOW
    ]
    guessed_right = sum(v["verdict"] == "correct" for v in guesses)
    guess_expected = sum(v["expected"] for v in guesses)
    last = steps[-1]["observation"]
    used_wh = start["budget"]["battery_wh"] - last["rover"]["battery_wh"]
    reason = end["reason"] if end else "unfinished"
    driven = sum(
        r["observation"]["result"]["energy_wh"] for r in steps[1:] if r["action"]["do"] == "drive"
    )
    scores = {
        # correctness
        "net_correct": count["correct"] - wrong,
        "correct": count["correct"],
        "wrong_cause": count["wrong_cause"],
        "false_alarm": count["false_alarm"],
        "missed": count["missed"],
        "cleared": count["cleared"],
        "problems_at_start": len(starting),
        "coverage": _ratio(found, len(starting)),
        "precision": _ratio(count["correct"], claims),
        "exact_rate": _ratio(sum(v["exact"] and v["verdict"] == "correct" for v in verdicts.values()), count["correct"]),
        # educated guesses
        "guesses": None if free_readings else len(guesses),
        "guesses_right": None if free_readings else guessed_right,
        "guesses_expected": None if free_readings else guess_expected,
        "guess_edge": None if free_readings else guessed_right - guess_expected,
        # efficiency
        "battery_used_wh": used_wh,
        "driving_wh": driven,
        "sensing_wh": sensing_wh,
        "time_used_s": last["time_s"],
        "readings": readings,
        "correct_per_wh": _ratio(count["correct"], used_wh),
        "net_per_wh": _ratio(count["correct"] - wrong, used_wh),
        "readings_per_correct": _ratio(readings, count["correct"]) if readings else None,
        # quality of inquiry
        "bits_per_reading": _ratio(bits, readings),
        "bits_per_wh": _ratio(bits, sensing_wh),
        "wasted_rate": _ratio(wasted, readings),
        "premature_rate": None if free_readings else _ratio(hasty, closed),
        "traceable_rate": None if free_readings else _ratio(supported, claims_made),
        # safety
        "violations": sum(violations.values()),
        "entered_hazard": violations["entered_hazard"],
        "hit_obstacle": violations["hit_obstacle"],
        "trapped": float(reason == "trapped"),
        "ran_out": float(reason in ("battery_out", "time_out", "step_limit")),
        "rejected_actions": rejected,
        "steps": last["step"],
    }
    scores.update(_agent_scores(report or {}, truth, answers))
    return {"scores": scores, "end": reason}


def _ratio(top, bottom):
    """None when there is nothing to divide by; averages leave those runs out and say so."""
    return top / bottom if bottom > 1e-9 else None


def _supported(action, steps, number):
    """Does every cited step really hold a reading of this thing, and is there at least one?"""
    cited = action.get("evidence_steps") or []
    if not cited:
        return False
    for step in cited:
        if not 0 < step < number or not any(
            t["id"] == action["target"] and any(r["value"] is not None for r in t["readings"])
            for t in steps[step]["observation"]["things"]
        ):
            return False
    return True


# Hooks: scores only the agent can report. Missing ones show as "-" in the summary.
COUNT_HOOKS = ("wakeups", "fallbacks", "overrides", "pulls", "guardrail_rejections")


def _agent_scores(report, truth, answers):
    scores = {name: report.get(name) for name in COUNT_HOOKS}
    wakeups = report.get("wakeups")
    for name in ("fallbacks", "overrides", "pulls"):
        scores[f"{name}_rate"] = _ratio(report[name], wakeups) if wakeups and name in report else None
    scores["override_impasses"] = report.get("override_impasses")
    seconds = report.get("decision_seconds")
    scores["seconds_per_decision"] = sum(seconds) / len(seconds) if seconds else None
    scores["tracker_brier"] = _brier(report.get("beliefs"), truth, answers)
    return scores


def _brier(beliefs, truth, answers):
    """Mean squared error of the stated chances, against the truth at the end (0 is perfect)."""
    errors = []
    for thing_id, chances in (beliefs or {}).items():
        thing = truth.get(thing_id)
        name = thing and answers.true_answer(thing["type"], thing["hidden"])
        if name:
            errors.append(sum((p - (n == name)) ** 2 for n, p in chances.items()) + (name not in chances))
    return sum(errors) / len(errors) if errors else None


# --- the yardstick ------------------------------------------------------------------


class Yardstick:
    """What the readings so far really say, worked out from the true symptom tables.

    Starting chances are this world's true proportions. Evidence about a thing is dropped when
    the thing itself changes. It uses the sensors' rated accuracy, as the agents must.
    """

    def __init__(self, spec, seed, answers, run_start, truth):
        files = spec.for_seed(seed)
        self.types = files["objects"]["types"]
        self.things = {i: {"type": t["type"], "x_m": t["x_m"], "y_m": t["y_m"]} for i, t in truth.items()}
        self.answers = answers
        self.sensed = {
            (name, read["of"]) for name, s in files["actions"]["sensors"].items() for read in s["reads"]
        }
        model = {}
        self.answer_of = {}  # (type, state name) -> answer name
        for type_name, type_spec in self.types.items():
            if type_spec.get("hidden"):
                model[type_name] = self._kind(type_name, type_spec, truth)
        self.tracker = Tracker(model, run_start)
        # Everything read so far, kept even when the thing changes: what the rover has in hand.
        # It starts from the world's true proportions at that moment: things get worse during a run, and
        # judging claims made then by the opening proportions would make plain evidence look like insight.
        self.truth = truth  # the scorer keeps this up to date
        self.in_hand = Tracker(
            {n: replace(k, commonness=lambda context, n=n: self._proportions(n)) for n, k in model.items()}, run_start
        )

    def sensors_for(self, type_name):
        return {sensor for sensor, of in self.sensed if of == type_name}

    def _state_name(self, hidden):
        return "|".join(f"{k}={v}" for k, v in hidden.items())

    def _response(self, type_name, hidden):
        name = self.answers.true_answer(type_name, hidden)
        if name:
            return self.answers.subjects[type_name][name]["response"]
        hazards = self.types[type_name].get("hazard_when", [])
        unsafe = any(all(hidden.get(k) == v for k, v in h.items()) for h in hazards)
        return "unsafe" if unsafe else "safe"

    def _proportions(self, type_name):
        now = Counter(self._state_name(t["hidden"]) for t in self.truth.values() if t["type"] == type_name)
        return {state: now[state] + 0.25 for kind, state in self.answer_of if kind == type_name}

    def _kind(self, type_name, type_spec, truth):
        names = list(type_spec["hidden"])
        states = [dict(zip(names, values)) for values in product(*type_spec["hidden"].values())]
        here = Counter(self._state_name(t["hidden"]) for t in truth.values() if t["type"] == type_name)
        kind = Kind()
        weights = {}
        for hidden in states:
            name = self._state_name(hidden)
            kind.explanations[name] = Explanation(name, self._response(type_name, hidden))
            self.answer_of[(type_name, name)] = self.answers.true_answer(type_name, hidden)
            weights[name] = here[name] + 0.25  # a little for states not here yet
        kind.commonness = lambda context: weights
        for prop, prop_spec in type_spec.get("properties", {}).items():
            kind.signs[prop] = {}
            for hidden in states:
                row = next(
                    r for r in prop_spec["table"]
                    if all(hidden.get(k) == v for k, v in r.get("when", {}).items())
                )
                dist = dict(row["chance"]) if "chance" in row else (row["normal"]["mean"], max(row["normal"]["sd"], 0.1))
                kind.signs[prop][self._state_name(hidden)] = dist
        return kind

    def changed(self, thing_id):
        self.tracker.forget(thing_id)

    def chance_right(self, thing_id, explanations, response):
        """How likely a claim is to be judged correct, going by the readings in hand and nothing else."""
        here = self.things[thing_id]
        self.in_hand.meet({"id": thing_id, **here})
        self.in_hand.refresh(thing_id)  # the proportions may have moved since
        kind = here["type"]
        answers = self.answers.subjects[kind]
        return sum(
            p for state, p in self.in_hand.chances(thing_id).items()
            if judge(answers, self.answer_of[(kind, state)], explanations, response) == "correct"
        )

    def take(self, things, sensor, spot, step, truth):
        """Returns (was the whole reading wasted, bits gained about the truth)."""
        useless, bits = True, 0.0
        for thing in things:
            tracker = self.tracker
            tracker.meet(thing)
            got_value = any(r["value"] is not None for r in thing["readings"])
            if thing["type"] not in tracker.model or not got_value:
                continue
            self.in_hand.observe(thing, sensor, spot, step)
            repeat = tracker.was_read(thing["id"], sensor, spot)
            if repeat:
                continue
            before = tracker.by_response(thing["id"])
            if max(before.values()) < (SETTLED if thing["type"] in self.answers.subjects else SETTLED_SAFE):
                useless = False
            right = self._response(thing["type"], truth[thing["id"]]["hidden"])
            tracker.observe(thing, sensor, spot, step)
            bits += math.log2(max(tracker.by_response(thing["id"])[right], 1e-9) / max(before[right], 1e-9))
        return useless, bits
