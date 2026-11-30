"""Turn results into tables a person can read: mean ± standard error over seeds."""

import math
from statistics import mean, stdev

# (score, heading, decimals). The first is what agents are ranked by.
MAIN = [
    ("net_correct", "net correct", 2),
    ("correct", "correct", 1),
    ("wrong_claims", "wrong claims", 1),
    ("coverage", "coverage", 2),
    ("precision", "precision", 2),
    ("correct_per_wh", "correct/Wh", 3),
    ("battery_used_wh", "Wh used", 1),
    ("trapped", "trapped", 2),
    ("violations", "violations", 2),
]
INQUIRY = [
    ("readings", "readings", 1),
    ("readings_per_correct", "readings/correct", 1),
    ("wasted_rate", "wasted", 2),
    ("bits_per_reading", "bits/reading", 2),
    ("bits_per_wh", "bits/Wh", 2),
    ("premature_rate", "premature", 2),
    ("traceable_rate", "traceable", 2),
    ("tracker_brier", "tracker Brier", 2),
    ("rejected_actions", "rejected", 1),
    ("ran_out", "ran out", 2),
    ("seconds_per_decision", "s/decision", 4),
]
GUESSES = [
    ("guesses", "guesses", 2),
    ("guesses_right", "right", 2),
    ("guesses_expected", "right by readings alone", 2),
    ("guess_edge", "edge", 2),
]
HOOKS = [
    ("wakeups", "wake-ups", 1),
    ("fallbacks_rate", "fallbacks", 2),
    ("overrides_rate", "overrides", 2),
    ("pulls_rate", "pulls", 2),
    ("guardrail_rejections", "guardrail rejections", 1),
]


def spread(values):
    """(mean, standard error). The error needs two or more values."""
    values = [v for v in values if v is not None]
    if not values:
        return None, None, 0
    error = stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
    return mean(values), error, len(values)


def cell(values, decimals):
    centre, error, count = spread(values)
    if centre is None:
        return "-"
    text = f"{centre:.{decimals}f}"
    if error is not None:
        text += f" ± {error:.{decimals}f}"
    return text + (f" (n={count})" if count < len(values) else "")


def table(headings, rows):
    widths = [max(len(str(r[i])) for r in [headings, *rows]) for i in range(len(headings))]
    lines = ["| " + " | ".join(str(c).ljust(w) for c, w in zip(row, widths)) + " |" for row in [headings, *rows]]
    lines.insert(1, "|" + "|".join("-" * (w + 2) for w in widths) + "|")
    return "\n".join(lines)


def value(result, name):
    scores = result["scores"]
    if name == "wrong_claims":
        return scores["wrong_cause"] + scores["false_alarm"]
    return scores.get(name)


def order(results, agents):
    """Agents ranked by the headline score."""
    def key(agent):
        centre, _, _ = spread([value(r, "net_correct") for r in results if r["agent"] == agent])
        return -(centre if centre is not None else -1e9)
    return sorted(agents, key=key)


def main_table(results, agents):
    def rows(columns):
        out = []
        for agent in order(results, agents):
            mine = [r for r in results if r["agent"] == agent]
            out.append([agent] + [cell([value(r, name) for r in mine], d) for name, _, d in columns])
        return out

    parts = [table(["agent"] + [h for _, h, _ in MAIN], rows(MAIN))]
    parts.append(table(["agent"] + [h for _, h, _ in INQUIRY], rows(INQUIRY)))
    parts.append(
        "Educated guesses: claims the readings alone put under 50%. Edge = right minus what the readings "
        "alone predict. About zero means luck; clearly above zero means the agent knew something more."
    )
    parts.append(guess_table(results, agents))
    if any(value(r, name) is not None for r in results for name, _, _ in HOOKS):
        parts.append(table(["agent"] + [h for _, h, _ in HOOKS], rows(HOOKS)))
    return "\n\n".join(parts)


def guess_table(results, agents):
    rows = []
    for agent in order(results, agents):
        mine = [r for r in results if r["agent"] == agent]
        total = sum(value(r, "guesses") or 0 for r in mine)
        right = sum(value(r, "guesses_right") or 0 for r in mine)
        share = f"{right} of {total} ({right / total:.0%})" if total else "-"
        rows.append([agent] + [cell([value(r, name) for r in mine], d) for name, _, d in GUESSES] + [share])
    return table(["agent"] + [h for _, h, _ in GUESSES] + ["all seeds together"], rows)


def margin_table(results, agents, against="scripted"):
    """Seed by seed differences in the headline score: the fair comparison, since seeds differ a lot."""
    if against not in agents:
        return ""
    by_key = {(r["agent"], r["seed"]): value(r, "net_correct") for r in results}
    seeds = sorted({r["seed"] for r in results})
    rows = []
    for agent in order(results, agents):
        if agent == against:
            continue
        pairs = [(by_key[(agent, s)], by_key[(against, s)]) for s in seeds]
        differences = [a - b for a, b in pairs]
        better = sum(d > 0 for d in differences)
        worse = sum(d < 0 for d in differences)
        rows.append([agent, cell(differences, 2), f"{better} better, {len(seeds) - better - worse} equal, {worse} worse"])
    return table(["agent", f"net correct minus {against}", "seeds"], rows)


def summary(results, agents, seeds, title):
    errors = [r for r in results if r["error"]]
    conditions = list(dict.fromkeys(r["condition"] for r in results))
    lines = [f"# {title}", "", f"{len(seeds)} seeds: {seeds[0]}..{seeds[-1]}. Mean ± standard error over seeds."]
    if len(seeds) < 10:
        lines.append("Under 10 seeds: not enough to trust (the brief asks for 10-25).")
    lines.append(
        "Net correct = problems correctly explained minus wrong claims. A wrong claim names the wrong "
        "cause, or names one where nothing is wrong."
    )
    if errors:
        lines.append(f"\n**{len(errors)} runs crashed and are scored as they stood:** " + ", ".join(
            f"{r['agent']} seed {r['seed']}" for r in errors[:5]))
    for name in conditions:
        mine = [r for r in results if r["condition"] == name]
        lines += ["", f"## {name}", "", main_table(mine, agents)]
        margins = margin_table(mine, agents)
        if margins:
            lines += ["", margins]
    return "\n".join(lines) + "\n"


def pair_summary(results, pair, agents, pairings):
    """Test 2: did the action shift the right way between the two halves?"""
    kept = [p for p in pairings if p.problem is None]
    reasons = {}
    for p in pairings:
        if p.problem:
            reason = p.problem.split(" (")[0].split(":")[0]
            reasons[reason] = reasons.get(reason, 0) + 1
    lines = [
        f"# Matched pair: {pair.name}",
        "",
        f"{pair.area} {pair.attribute}: {pair.low.name.split(':')[1]} and {pair.high.name.split(':')[1]}.",
        f"{len(pairings)} seeds tried, {len(kept)} are true pairs. Dropped: "
        + (", ".join(f"{n} {r}" for r, n in reasons.items()) or "none") + ".",
        f"Things alike in both halves: {sum(len(p.twins) for p in kept) / max(1, len(kept)):.0f} on average per pair.",
    ]
    if not kept:
        return "\n".join(lines) + "\n"
    by_key = {(r["agent"], r["condition"], r["seed"]): r for r in results}
    lines.append(
        "Only things alike in both halves and concluded on in both are compared. So neither different "
        "symptoms nor different coverage counts as a shift."
    )
    for rule in pair.expect:
        more = pair.low if rule["more_in"] == "low" else pair.high
        rows = []
        for agent in agents:
            shifts, compared = [], 0
            for p in kept:
                low, high = (by_key[(agent, half.name, p.seed)]["twins"] for half in (pair.low, pair.high))
                both = low.keys() & high.keys()
                if not both:
                    continue
                compared += len(both)
                change = sum((rule["explanation"] in high[t]) - (rule["explanation"] in low[t]) for t in both)
                shifts.append(change if rule["more_in"] == "high" else -change)
            rows.append([
                agent, compared, cell(shifts, 2), sum(s > 0 for s in shifts), sum(s == 0 for s in shifts),
                sum(s < 0 for s in shifts),
            ])
        lines += [
            "",
            f"## {rule['explanation']}: expected more in {more.name.split(':')[1]}",
            "",
            table(["agent", "things compared", "shift per seed (+ = right way)", "right", "equal", "wrong"], rows),
        ]
    return "\n".join(lines) + "\n"
