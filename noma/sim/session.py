"""One run: a simulator plus its log file. Headless and live mode both use this."""

import json
from datetime import datetime
from pathlib import Path

from noma.sim.engine import ENGINE_VERSION, Sim
from noma.sim.worldfile import WorldSpec, load_world, with_changes


class Session:
    """Runs a Sim and writes one JSON record per line.

    `watcher`, if given, is called with every record as it is written (live mode uses this).
    """

    def __init__(self, spec: WorldSpec, seed: int, agent: str, log_path=None, watcher=None):
        self.spec = spec
        self.seed = seed
        self.watcher = watcher
        self.log_path = Path(log_path) if log_path else None
        self._file = None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self.log_path, "x", encoding="utf-8")  # never overwrite a run
        self.sim = Sim(spec, seed)
        self.run_start, self.observation = self.sim.run_start, None
        self.end = None
        self._record(
            {
                "log": "header",
                "seed": seed,
                "world_dir": str(spec.folder),
                "world_hash": spec.hash,
                "changes": spec.changes,
                "attempt": self.sim.world.attempt,
                "engine": ENGINE_VERSION,
                "agent": agent,
                "run_start": self.run_start,
            }
        )
        _, self.observation = self.sim.reset()
        self._record_step(None)

    def step(self, action):
        """Returns (observation, run_end or None), exactly what a brain may see."""
        self.observation, self.end = self.sim.step(action)
        self._record_step(action)
        if self.end:
            self._close()
        return self.observation, self.end

    def abort(self):
        if not self.end:
            self.end = self.sim.abort()
            self._close()

    def _record_step(self, action):
        self._record(
            {
                "log": "step",
                "step": self.observation["step"],
                "action": action,
                "observation": self.observation,
                "truth": self.sim.last_truth,
            }
        )

    def _close(self):
        self._record({"log": "end", "run_end": self.end})
        if self._file:
            self._file.close()
            self._file = None

    def _record(self, record):
        if self._file:
            self._file.write(json.dumps(record, separators=(",", ":")) + "\n")
            self._file.flush()
        if self.watcher:
            self.watcher(record)


def log_path_for(spec: WorldSpec, seed: int, agent: str, folder="runs") -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
    return Path(folder) / f"{spec.name}-s{seed}-{agent}-{stamp}.jsonl"


def read_log(path) -> list[dict]:
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def replay(path, log_path=None) -> list[str]:
    """Run a log's actions again. Returns the differences found (empty means identical)."""
    records = read_log(path)
    header = records[0]
    spec = load_world(header["world_dir"])
    if header.get("changes"):
        spec = with_changes(spec, header["changes"])
    problems = []
    if spec.hash != header["world_hash"]:
        problems.append("the world files have changed since this run")
    session = Session(spec, header["seed"], "replay", log_path)
    for record in records[1:]:
        if record["log"] == "step":
            if record["action"] is not None:
                if session.end:
                    problems.append(f"the replay ended before step {record['step']}")
                    break
                session.step(record["action"])
            if json.loads(json.dumps(session.observation)) != record["observation"]:
                problems.append(f"step {record['step']}: the observation differs")
            if json.loads(json.dumps(session.sim.last_truth)) != record["truth"]:
                problems.append(f"step {record['step']}: the truth differs")
        elif record["log"] == "end":
            if record["run_end"]["reason"] == "aborted":
                session.abort()
            if session.end != record["run_end"]:
                problems.append("the run ended differently")
    if not session.end:
        session.abort()  # the original was cut off too
    return problems
