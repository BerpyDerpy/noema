"""Run agents over seeds, headless, and collect scores.

Every agent meets the same seeds, and on one seed the same world and the same noise.
Agents are handed copies of messages and the knowledge folder; the records the scorer
reads (which hold the truth) are captured separately.
"""

import json
import multiprocessing
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from noma.agents.registry import AGENTS
from noma.bench.scoring import SCORER_VERSION, load_answers, score_run
from noma.knowledge import load_knowledge
from noma.sim import rng
from noma.sim.session import Session
from noma.sim.worldfile import WorldSpec


@dataclass
class Job:
    spec: WorldSpec
    condition: str
    seed: int
    agent: str
    knowledge_dir: str
    log_path: str | None
    pair_twins: list[str] | None = None


class SeedRefused(Exception):
    pass


def check_seeds(spec: WorldSpec, seeds: list[int], allow_locked: bool):
    """The development-seed guard. Locked seeds run only on the user's explicit flag."""
    if len(set(seeds)) != len(seeds):
        raise SeedRefused("a seed is listed twice; it would be counted twice")
    refused = [s for s in seeds if not spec.is_development_seed(s)]
    if refused and not allow_locked:
        raise SeedRefused(f"not development seeds for {spec.name}: {refused}")


def copied(message):
    return json.loads(json.dumps(message))


def run_one(job: Job) -> dict:
    """One agent on one seed. A crash is recorded and scored, never dropped."""
    spec = job.spec
    knowledge = load_knowledge(job.knowledge_dir)
    answers = load_answers(spec.folder, spec)
    records = []
    session = Session(spec, job.seed, job.agent, job.log_path, watcher=records.append)
    report, error, seconds, free = {}, None, [], AGENTS[job.agent].free_readings
    try:
        # Not the seed itself: from that an agent could rebuild the world.
        number = rng.integer(rng.uniform(job.seed, "agent number", job.agent), 1, 10**9)
        agent = AGENTS[job.agent](copied(session.run_start), knowledge, number)
        if free:
            agent.take_everything(session.sim.all_readings())
        while not session.end:
            observation = copied(session.observation)
            began = time.perf_counter()
            message = agent.act(observation)
            seconds.append(time.perf_counter() - began)
            session.step(message)
        report = agent.report()
    except Exception:
        error = traceback.format_exc()
        session.abort()
    report = {"decision_seconds": seconds, **report}
    result = score_run(records, spec, answers, report, free)
    return {
        "agent": job.agent, "condition": job.condition, "seed": job.seed, "world": spec.name,
        "world_hash": spec.hash, "knowledge_hash": knowledge.hash, "scoring_hash": answers.hash, "scorer": SCORER_VERSION,
        "attempt": session.sim.world.attempt, "error": error, "log": job.log_path, **result,
        "twins": twin_conclusions(records, job.pair_twins) if job.pair_twins is not None else None,
    }


def twin_conclusions(records, twins):
    """For matched pairs: thing -> last explanations named, for things the same in both halves."""
    twins, last = set(twins), {}
    for record in records:
        if record["log"] == "step" and record["action"] and record["observation"]["result"]["status"] == "done":
            if record["action"]["do"] == "conclude" and record["action"]["target"] in twins:
                last[record["action"]["target"]] = record["action"]["explanations"]
    return last


def run_jobs(jobs: list[Job], workers: int, progress=None) -> list[dict]:
    """Results come back in job order, however many workers there are."""
    results = []
    if workers <= 1:
        stream = map(run_one, jobs)
        for done, result in enumerate(stream, 1):
            results.append(result)
            progress and progress(done, len(jobs))
        return results
    with multiprocessing.get_context("spawn").Pool(workers) as processes:
        for done, result in enumerate(processes.imap(run_one, jobs), 1):
            results.append(result)
            progress and progress(done, len(jobs))
    return results


def make_jobs(conditions, seeds, agents, knowledge_dir, folder: Path, keep_logs: bool) -> list[Job]:
    jobs = []
    for condition in conditions:
        for seed in seeds:
            for agent in agents:
                name = f"{condition.name}-s{seed}-{agent}".replace("/", "_per_").replace(" ", "_").replace(":", "-")
                log = str(folder / "logs" / f"{name}.jsonl") if keep_logs else None
                jobs.append(Job(condition.spec, condition.name, seed, agent, str(knowledge_dir), log))
    return jobs


def save(results: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, separators=(",", ":")) + "\n")
