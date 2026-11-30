"""Command line. Run `python -m noma --help`."""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from noma.agents.registry import AGENTS
from noma.bench import conditions as conditions_module
from noma.bench import harness, report
from noma.live.server import serve
from noma.sim.demo_agent import DemoAgent
from noma.sim.session import Session, log_path_for, replay
from noma.sim.worldfile import WorldFileError, load_world


def main():
    parser = argparse.ArgumentParser(prog="noma")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="headless run with the demo agent, writing a log")
    run.add_argument("--world", required=True, help="world folder")
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--max-steps", type=int, default=300, help="stop the demo agent after this many steps")

    again = commands.add_parser("replay", help="re-run a log headless and check it comes out identical")
    again.add_argument("log")

    live = commands.add_parser("live", help="watch and drive in the browser")
    live.add_argument("--world", required=True)
    live.add_argument("--seed", type=int, default=1)
    live.add_argument("--port", type=int, default=8600)

    check = commands.add_parser("check", help="check a world folder for mistakes")
    check.add_argument("world")

    bench = commands.add_parser("bench", help="run agents over seeds and print a comparison")
    pairs = commands.add_parser("pairs", help="make matched pairs for a visible setting and compare the halves")
    for command in (bench, pairs):
        command.add_argument("--world", required=True)
        command.add_argument("--seeds", type=_seeds, default=list(range(1, 21)), help="such as 1-20 or 3,5,9")
        command.add_argument("--agents", default="all", help="names separated by commas, or all")
        command.add_argument("--knowledge", help="knowledge folder (default: the one named like the world)")
        command.add_argument("--conditions-file", help="use this instead of the world's conditions.yaml")
        command.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
        command.add_argument("--out", help="results folder (default: runs/<name and time>)")
        command.add_argument("--no-logs", action="store_true", help="don't keep a log of every run")
    bench.add_argument("--conditions", default="base", help="names separated by commas, or all")
    pairs.add_argument("--pair", required=True)
    pairs.add_argument("--list", action="store_true", help="only list which seeds make true pairs")

    for command in (run, live, bench, pairs):
        command.add_argument(
            "--allow-locked-seeds",
            action="store_true",
            help="permit seeds outside the development range (project lead only)",
        )

    args = parser.parse_args()
    try:
        return globals()[f"_{args.command}"](args)
    except (WorldFileError, FileNotFoundError, harness.SeedRefused, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _seed_allowed(spec, args) -> bool:
    if spec.is_development_seed(args.seed) or args.allow_locked_seeds:
        return True
    print(f"error: {args.seed} is not a development seed for {spec.name}", file=sys.stderr)
    return False


def _run(args):
    spec = load_world(args.world)
    if not _seed_allowed(spec, args):
        return 1
    session = Session(spec, args.seed, "demo", log_path_for(spec, args.seed, "demo"))
    agent = DemoAgent(session.run_start)
    for _ in range(args.max_steps):
        session.step(agent.act(session.observation))
        if session.end:
            break
    session.abort()
    print(json.dumps(session.end))
    print(f"log: {session.log_path}")
    return 0


def _replay(args):
    problems = replay(args.log)
    print("\n".join(problems) if problems else "identical")
    return 1 if problems else 0


def _live(args):
    spec = load_world(args.world)
    if not _seed_allowed(spec, args):
        return 1
    serve(spec, args.seed, args.port, args.allow_locked_seeds)
    return 0


def _seeds(text):
    """"1-20" or "3,5,9" or a mix."""
    seeds = []
    for part in text.split(","):
        first, dash, last = part.strip().partition("-")
        seeds += range(int(first), int(last) + 1) if dash else [int(first)]
    return seeds


def _chosen(text, available, what):
    names = list(available) if text == "all" else [n.strip() for n in text.split(",")]
    for name in names:
        if name not in available:
            raise ValueError(f"there is no {what} '{name}' (choose from: {', '.join(available)})")
    return names


def _prepare(args):
    spec = load_world(args.world)
    harness.check_seeds(spec, args.seeds, args.allow_locked_seeds)
    agents = _chosen(args.agents, AGENTS, "agent")
    knowledge = Path(args.knowledge) if args.knowledge else Path("knowledge") / spec.folder.resolve().name
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = Path(args.out) if args.out else Path("runs") / f"{args.command}-{spec.name}-{stamp}"
    if (folder / "results.jsonl").exists():
        raise ValueError(f"{folder} already holds results")
    conditions, pairs = conditions_module.load_conditions(spec, args.conditions_file)
    return spec, agents, knowledge, folder, conditions, pairs


def _progress(done, total):
    if sys.stderr.isatty():
        print(f"\r{done}/{total} runs", end="\n" if done == total else "", file=sys.stderr, flush=True)


def _deliver(results, text, folder):
    harness.save(results, folder / "results.jsonl")
    (folder / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved in {folder}")
    return 1 if any(r["error"] for r in results) else 0


def _bench(args):
    spec, agents, knowledge, folder, conditions, _ = _prepare(args)
    chosen = [conditions[n] for n in _chosen(args.conditions, conditions, "condition")]
    jobs = harness.make_jobs(chosen, args.seeds, agents, knowledge, folder, not args.no_logs)
    results = harness.run_jobs(jobs, args.workers, _progress)
    return _deliver(results, report.summary(results, agents, args.seeds, f"Baselines on {spec.name}"), folder)


def _pairs(args):
    spec, agents, knowledge, folder, _, pairs = _prepare(args)
    pair = pairs[_chosen(args.pair, pairs, "pair")[0]]
    matched = [conditions_module.match(pair, seed) for seed in args.seeds]
    if args.list:
        for m in matched:
            print(f"seed {m.seed}: " + (m.problem or f"true pair, {len(m.twins)} things alike"))
        return 0
    jobs = []
    for m in matched:
        if m.problem is None:
            new = harness.make_jobs([pair.low, pair.high], [m.seed], agents, knowledge, folder, not args.no_logs)
            for job in new:
                job.pair_twins = m.twins
            jobs += new
    results = harness.run_jobs(jobs, args.workers, _progress)
    return _deliver(results, report.pair_summary(results, pair, agents, matched), folder)


def _check(args):
    spec = load_world(args.world)
    print(f"{spec.name}: ok ({spec.hash})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
