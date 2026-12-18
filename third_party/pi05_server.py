"""Minimal pi0.5 policy server (runs in the openpi env: third_party/openpi/.venv, Python 3.11, JAX).

Same wire protocol as third_party/groot_server.py (see policy_client.py): plain Python types and raw bytes over
multiprocessing.connection.

  {"cmd": "modality"}                         -> {"video": {...}, "state": {...}, "action": {...}}
  {"cmd": "get_action", "task": str,
   "video": {"ego_view": {"data": bytes, "shape": [T, H, W, 3]}},      uint8 RGB, the last frame is used
   "state": {"state": [[...] * 29] * T}}                               joint angles, the last row is used
                                              -> {"action": {"actions": [[...] * 29] * horizon}, "ms": float}
  {"cmd": "reset"} / {"cmd": "shutdown"}

Usage: .venv/bin/python ../pi05_server.py --config pi05_g1|pi05_g1_lora --checkpoint <dir or gs:// url> [--port N]
The normalization statistics come from the checkpoint (fine-tuned checkpoints carry them in assets/); for the
base checkpoint, which has none for this robot, they are read from --norm_stats (default: the dataset statistics
written by scripts/compute_norm_stats.py, see pi05_g1_config.norm_stats_dir).
"""
import argparse
import logging
import os
import pathlib
import sys
import time
from multiprocessing.connection import Listener

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")      # do not grab 75 % of the GPU up front

import numpy as np  # noqa: E402

logging.basicConfig(level=logging.INFO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pi05_g1")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--norm_stats", default=None)
    ap.add_argument("--port", type=int, default=6031)
    args = ap.parse_args()

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import pi05_g1_config as g1
    from openpi.policies import policy_config
    from openpi.shared import download, normalize

    cfg = g1.CONFIGS[args.config]
    t = time.time()
    ckpt = pathlib.Path(download.maybe_download(args.checkpoint))
    has_stats = (ckpt / "assets" / g1.DATASET / "norm_stats.json").exists()
    stats_dir = None if has_stats and args.norm_stats is None else pathlib.Path(args.norm_stats or g1.norm_stats_dir(cfg))
    norm_stats = normalize.load(stats_dir) if stats_dir is not None else None
    policy = policy_config.create_trained_policy(cfg, ckpt, norm_stats=norm_stats)
    logging.info(f"norm stats from {'the checkpoint' if stats_dir is None else stats_dir}")
    # the first call compiles the sampler (tens of seconds): do it before announcing READY
    dummy = {"observation/image": np.zeros((360, 640, 3), np.uint8),
             "observation/state": np.zeros(g1.STATE_DIM, np.float32), "prompt": "warm up"}
    policy.infer(dummy)
    logging.info(f"model loaded and compiled in {time.time() - t:.1f}s")
    modality = {"video": {"keys": ["ego_view"], "delta_indices": [0]},
                "state": {"keys": ["state"], "delta_indices": [0], "dim": g1.STATE_DIM},
                "action": {"keys": ["actions"], "delta_indices": list(range(cfg.model.action_horizon)),
                           "dim": g1.STATE_DIM},
                "config": args.config, "checkpoint": ckpt.name}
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
                        conn.send({"ok": True})
                        continue
                    if cmd == "modality":
                        conn.send(modality)
                        continue
                    try:
                        v = msg["video"]["ego_view"]
                        frame = np.frombuffer(v["data"], np.uint8).reshape(v["shape"])[-1]
                        obs = {"observation/image": frame,
                               "observation/state": np.asarray(msg["state"]["state"], np.float32)[-1],
                               "prompt": msg["task"]}
                        t = time.perf_counter()
                        out = policy.infer(obs)
                        conn.send({"action": {"actions": np.asarray(out["actions"], np.float32).tolist()},
                                   "ms": (time.perf_counter() - t) * 1000})
                    except Exception as e:  # report to the client instead of killing the server
                        logging.exception("get_action failed")
                        conn.send({"error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
