"""Headless logs, replay, live server and the Gymnasium adapter."""

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from noma.live.server import LiveRun, make_handler
from noma.sim.demo_agent import DemoAgent
from noma.sim.messages import action
from noma.sim.session import Session, read_log, replay


def demo_run(spec, path, steps=40, seed=6):
    session = Session(spec, seed, "demo", path)
    agent = DemoAgent(session.run_start)
    for _ in range(steps):
        session.step(agent.act(session.observation))
        if session.end:
            break
    session.abort()
    return session


def test_log_has_everything(spec, tmp_path):
    path = tmp_path / "run.jsonl"
    demo_run(spec, path)
    records = read_log(path)
    assert [r["log"] for r in records][0] == "header" and records[-1]["log"] == "end"
    steps = [r for r in records if r["log"] == "step"]
    assert [r["step"] for r in steps] == list(range(len(steps)))
    assert set(records[0]) == {"log", "seed", "world_dir", "world_hash", "changes", "attempt", "engine", "agent", "run_start"}
    full = steps[0]["truth"]["full"]
    assert all({"type", "x_m", "y_m", "hidden", "properties"} == set(t) for t in full.values())
    assert all({"changed", "causes", "violations"} == set(r["truth"]) for r in steps[1:])


def test_logged_changes_add_up_to_the_final_truth(farm, tmp_path):
    path = tmp_path / "run.jsonl"
    session = Session(farm, 4, "test", path)
    for _ in range(10):
        session.step(action(session.observation["step"], "wait", duration_s=1400))
    session.abort()
    truth = {}
    for r in read_log(path):
        if r["log"] == "step":
            truth.update(r["truth"].get("full", {}))
            for i, change in r["truth"].get("changed", {}).items():
                truth[i] = {**truth[i], **change}
    world = session.sim.world
    assert truth == {i: json.loads(json.dumps(world.truth_of(t))) for i, t in world.things.items()}
    assert any(r.get("truth", {}).get("causes") for r in read_log(path))


def test_replay_is_identical(spec, tmp_path):
    path = tmp_path / "run.jsonl"
    demo_run(spec, path)
    assert replay(path) == []


def test_replay_notices_a_difference(farm, tmp_path):
    path = tmp_path / "run.jsonl"
    demo_run(farm, path)
    records = read_log(path)
    records[5]["observation"]["time_s"] += 1
    path.write_text("\n".join(json.dumps(r) for r in records))
    assert replay(path) == ["step 4: the observation differs"]


def test_a_run_is_never_overwritten(farm, tmp_path):
    path = tmp_path / "run.jsonl"
    demo_run(farm, path, 2)
    with pytest.raises(FileExistsError):
        Session(farm, 1, "x", path)


# --- live mode ---

@pytest.fixture
def live(spec, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = LiveRun(spec, 3)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(run))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    run.url = f"http://127.0.0.1:{server.server_port}"
    yield run
    run.stop()
    server.shutdown()
    server.server_close()


def post(live, path, body, kind="application/json"):
    request = urllib.request.Request(live.url + path, json.dumps(body).encode(), {"Content-Type": kind})
    try:
        with urllib.request.urlopen(request) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as error:
        return error.code


def test_page_stream_and_driving(live):
    page = urllib.request.urlopen(live.url + "/").read().decode()
    assert "http://" not in page and "https://" not in page  # works offline
    stream = urllib.request.urlopen(live.url + "/events")
    def next_record():
        while True:
            line = stream.readline().decode()
            if line.startswith("data: "):
                return json.loads(line[6:])
    assert [next_record()["log"] for _ in range(3)] == ["display", "header", "step"]
    reply = post(live, "/action", action(0, "wait", duration_s=60))
    assert reply["observation"]["time_s"] == 60
    assert next_record()["observation"] == reply["observation"]
    live.show_brain({"anything": 1})
    assert next_record() == {"log": "brain", "state": {"anything": 1}}
    stream.close()


def test_new_run_and_seed_limits(live):
    assert post(live, "/new", {"seed": 5}) == {"ok": True}
    assert live.session.seed == 5
    assert post(live, "/new", {"seed": 10**6}) == 400
    assert post(live, "/new", {"seed": "x"}) == 400
    assert post(live, "/action", {}, kind="text/plain") == 415


def test_a_hand_driven_run_replays_headless(live):
    post(live, "/action", action(0, "sense", sensor=live.session.run_start["sensors"][0]["name"]))
    post(live, "/action", action(1, "wait", duration_s=2000))
    reply = post(live, "/action", action(2, "finish"))
    assert reply["run_end"]["reason"] == "finished"
    assert post(live, "/action", action(3, "finish")) == {"error": "the run has ended"}
    assert replay(live.session.log_path) == []


# --- Gymnasium ---

@pytest.mark.filterwarnings("ignore")
def test_gymnasium(spec):
    from gymnasium.utils.env_checker import check_env
    from noma.sim.gym_adapter import NomaEnv

    env = NomaEnv(spec.folder)
    check_env(env, skip_render_check=True)
    first, info = env.reset(seed=9)
    assert info["run_start"]["type"] == "run_start"
    env.action_space.seed(0)
    for _ in range(200):
        _, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert reward == 0 and info["observation"]["type"] == "observation"
        assert info["observation"]["result"]["reason"] != "malformed"
        if terminated or truncated:
            break
    again, _ = env.reset(seed=9)
    assert (first == again).all()
    _, _, terminated, truncated, _ = env.step(action(0, "finish"))
    assert terminated and not truncated
