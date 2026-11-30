"""Command line. Run `python -m noma --help`."""

import argparse
import json
import sys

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

    for command in (run, live):
        command.add_argument(
            "--allow-locked-seeds",
            action="store_true",
            help="permit seeds outside the development range (project lead only)",
        )

    args = parser.parse_args()
    try:
        return globals()[f"_{args.command}"](args)
    except (WorldFileError, FileNotFoundError) as error:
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


def _check(args):
    spec = load_world(args.world)
    print(f"{spec.name}: ok ({spec.hash})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
