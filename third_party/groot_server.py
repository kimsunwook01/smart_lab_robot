"""Minimal GR00T N1.7 policy server (runs in the Python 3.12 Isaac-GR00T env: third_party/Isaac-GR00T/.venv).

The simulator (Python 3.10 `Robot_Vision` env) connects with multiprocessing.connection. Only plain Python types
and raw bytes cross the connection (numpy 1.x / 2.x pickles are not compatible between the two envs):

  {"cmd": "modality"}                         -> {"video": {...}, "state": {...}, "action": {...}}
  {"cmd": "get_action", "task": str,
   "video": {key: {"data": bytes, "shape": [T, H, W, 3]}},     uint8 RGB
   "state": {key: [[...] * D] * T}}                            float
                                              -> {"action": {key: [[...] * D] * horizon}, "ms": float}
  {"cmd": "reset"} / {"cmd": "shutdown"}

Usage: .venv/bin/python groot_server.py --model_path <dir> [--embodiment_tag REAL_G1] [--port 6021]
       [--modality_config <file.py>]   (registers a NEW_EMBODIMENT config, e.g. third_party/g1_inspire_config.py)
"""
import argparse
import logging
import time
from multiprocessing.connection import Listener

import numpy as np

logging.basicConfig(level=logging.INFO)


def _modality(policy):
    out = {}
    for name, cfg in policy.get_modality_config().items():
        out[name] = {"keys": list(cfg.modality_keys), "delta_indices": list(cfg.delta_indices)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--embodiment_tag", default="REAL_G1")
    ap.add_argument("--port", type=int, default=6021)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--modality_config", default=None)
    args = ap.parse_args()
    if args.modality_config:
        import importlib.util
        spec = importlib.util.spec_from_file_location("modality_config", args.modality_config)
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    t = time.time()
    policy = Gr00tPolicy(embodiment_tag=args.embodiment_tag, model_path=args.model_path, device=args.device)
    logging.info(f"model loaded in {time.time() - t:.1f}s")
    modality = _modality(policy)
    lang_key = modality["language"]["keys"][0]
    with Listener(("127.0.0.1", args.port), authkey=b"groot") as listener:
        print("READY", flush=True)
        while True:
            with listener.accept() as conn:
                while True:
                    try:
                        msg = conn.recv()
                    except EOFError:
                        break
                    cmd = msg.get("cmd")
                    if cmd == "shutdown":
                        return
                    if cmd == "reset":
                        policy.reset()
                        conn.send({"ok": True})
                        continue
                    if cmd == "modality":
                        conn.send(modality)
                        continue
                    try:
                        obs = {
                            "video": {k: np.frombuffer(v["data"], np.uint8).reshape(v["shape"])[None]
                                      for k, v in msg["video"].items()},
                            "state": {k: np.asarray(v, np.float32)[None] for k, v in msg["state"].items()},
                            "language": {lang_key: [[msg["task"]]]},
                        }
                        t = time.perf_counter()
                        action, _ = policy.get_action(obs)
                        conn.send({"action": {k: np.asarray(v)[0].tolist() for k, v in action.items()},
                                   "ms": (time.perf_counter() - t) * 1000})
                    except Exception as e:  # report to the client instead of killing the server
                        logging.exception("get_action failed")
                        conn.send({"error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
