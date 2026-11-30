"""Live mode: streams a run to a browser page and takes hand-driving actions back.

The page is for the operator, so it also receives the truth (shown only if switched on).
It sends the same action messages a brain would. Only this computer can connect.
"""

import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from noma.sim.session import Session, log_path_for

PAGE = Path(__file__).with_name("page.html")


class LiveRun:
    """The current run and everyone watching it."""

    def __init__(self, spec, seed, allow_any_seed=False):
        self.spec = spec
        self.allow_any_seed = allow_any_seed
        self.lock = threading.Lock()
        self.watchers: list[queue.Queue] = []
        self.history: list[dict] = []
        self.session = None
        self.start(seed)

    def start(self, seed: int):
        with self.lock:
            if self.session:
                self.session.abort()
            self.history = []
            self._send({"log": "display", "display": self.spec.raw["display"]})
            self.session = Session(
                self.spec, seed, "manual", log_path_for(self.spec, seed, "manual"), watcher=self._send
            )

    def act(self, message):
        with self.lock:
            if self.session.end:
                return {"error": "the run has ended"}
            observation, end = self.session.step(message)
            return {"observation": observation, "run_end": end}

    def show_brain(self, state: dict):
        """For later milestones: publish the brain's state to the page's side panel."""
        with self.lock:
            self._send({"log": "brain", "state": state})

    def stop(self):
        with self.lock:
            self.session.abort()

    def watch(self) -> queue.Queue:
        """A queue that first replays everything so far, then follows along."""
        with self.lock:
            mailbox = queue.Queue()
            for record in self.history:
                mailbox.put(record)
            self.watchers.append(mailbox)
            return mailbox

    def unwatch(self, mailbox):
        with self.lock:
            self.watchers.remove(mailbox)

    def _send(self, record):
        record = json.loads(json.dumps(record))  # a frozen copy
        self.history.append(record)
        for mailbox in self.watchers:
            mailbox.put(record)


def make_handler(live: LiveRun):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self._reply(200, "text/html; charset=utf-8", PAGE.read_bytes())
            elif self.path == "/events":
                self._stream()
            else:
                self._reply(404, "text/plain", b"not found")

        def do_POST(self):
            # Requiring JSON keeps other websites open in the browser from posting here.
            if self.headers.get("Content-Type") != "application/json":
                return self._reply(415, "text/plain", b"send application/json")
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            except ValueError:
                return self._json(400, {"error": "not JSON"})
            if self.path == "/action":
                return self._json(200, live.act(body))
            if self.path == "/new":
                seed = body.get("seed") if isinstance(body, dict) else None
                if not isinstance(seed, int) or isinstance(seed, bool):
                    return self._json(400, {"error": "seed must be a whole number"})
                if not live.allow_any_seed and not live.spec.is_development_seed(seed):
                    return self._json(400, {"error": f"{seed} is not a development seed"})
                live.start(seed)
                return self._json(200, {"ok": True})
            return self._json(404, {"error": "not found"})

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            mailbox = live.watch()
            try:
                while True:
                    try:
                        line = f"data: {json.dumps(mailbox.get(timeout=10))}\n\n"
                    except queue.Empty:
                        line = ": still here\n\n"
                    self.wfile.write(line.encode())
                    self.wfile.flush()
            except OSError:
                pass  # the page was closed
            finally:
                live.unwatch(mailbox)

        def _json(self, code, data):
            self._reply(code, "application/json", json.dumps(data).encode())

        def _reply(self, code, kind, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Handler


def serve(spec, seed: int, port: int, allow_any_seed=False):
    live = LiveRun(spec, seed, allow_any_seed)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(live))
    server.daemon_threads = True
    print(f"{spec.name}, seed {seed}: open http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        live.stop()
        server.server_close()
