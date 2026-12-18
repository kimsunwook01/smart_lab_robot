"""Client for a VLA policy server that runs in another Python environment (GR00T, openpi, ...).

The notebooks run in the Python 3.10 simulation environment; each VLA lives in its own environment with a small
server script (third_party/groot_server.py, third_party/pi05_server.py). Both sides talk over
multiprocessing.connection and exchange only plain Python types and raw bytes, because numpy 1.x and 2.x pickles
are not compatible between the environments:

  {"cmd": "modality"}                                         -> description of the policy's inputs / outputs
  {"cmd": "get_action", "task": str,
   "video": {key: {"data": bytes, "shape": [T, H, W, 3]}},    uint8 RGB
   "state": {key: [[...] * D] * T}}                           -> {"action": {key: [[...] * D] * horizon}, "ms": float}
  {"cmd": "reset"} / {"cmd": "shutdown"}

Only one server runs at a time (each takes several GB of GPU memory): starting a new PolicyClient shuts down
the previous one, and every server gets a free port. The server prints READY when it is listening.
"""
import atexit
import socket
import subprocess
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

_SERVERS = []          # running clients in this process, newest last


def stop_all():
    """Shut down every policy server started from this process (frees the GPU)."""
    while _SERVERS:
        _SERVERS.pop().close()


class PolicyClient:
    """Starts `cmd + ["--port", port]` in `cwd` and talks to it.

    name: label used in messages; log_path: server stdout/stderr; env: environment for the server process."""

    def __init__(self, cmd, cwd, log_path, name="policy", env=None, timeout=900, authkey=b"groot"):
        stop_all()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.name, self.conn, self.broken = name, None, False
        self.cmd = [str(c) for c in cmd]
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "w") as log:
            self.proc = subprocess.Popen(self.cmd + ["--port", str(self.port)], cwd=cwd, env=env, stdout=log,
                                         stderr=subprocess.STDOUT)
        _SERVERS.append(self)
        atexit.register(self.close)
        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                tail = self.log_path.read_text(errors="ignore").splitlines()[-15:]
                raise RuntimeError(f"{name} server exited:\n" + "\n".join(tail))
            if "READY" in self.log_path.read_text(errors="ignore"):       # listening and waiting in accept()
                self.conn = Client(("127.0.0.1", self.port), authkey=authkey)
                break
            if time.time() - t0 > timeout:
                self.close()
                raise TimeoutError(f"{name} server did not start in {timeout}s (see {self.log_path})")
            time.sleep(1.0)
        self.load_s = time.time() - t0

    def alive(self):
        return self.proc.poll() is None and self.conn is not None and not self.broken

    def call(self, msg):
        try:
            self.conn.send(msg)
            r = self.conn.recv()
        except BaseException:          # interrupted mid-request: the reply stream is out of sync, do not reuse
            self.broken = True
            raise
        if isinstance(r, dict) and "error" in r:
            raise RuntimeError(r["error"])
        return r

    def modality(self):
        return self.call({"cmd": "modality"})

    def get_action(self, video, state, task):
        """video: {key: (T, H, W, 3) uint8}; state: {key: (D,)}; returns ({key: (horizon, D)}, ms)."""
        vid = {}
        for k, frames in video.items():
            frames = np.ascontiguousarray(frames, np.uint8)
            vid[k] = {"data": frames.tobytes(), "shape": list(frames.shape)}
        r = self.call({"cmd": "get_action", "task": task, "video": vid,
                       "state": {k: [np.asarray(v, np.float32).ravel().tolist()] for k, v in state.items()}})
        return {k: np.asarray(v, np.float32) for k, v in r["action"].items()}, r["ms"]

    def close(self):
        if self.proc.poll() is None:
            ok = self.conn is not None and not self.broken
            if ok:
                try:
                    self.conn.send({"cmd": "shutdown"})
                except Exception:
                    pass
            try:
                self.proc.wait(20 if ok else 0.1)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        if self in _SERVERS:
            _SERVERS.remove(self)
