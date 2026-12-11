"""Minimal MolmoBot-RBY1 policy server (runs in the Python 3.11 `molmobot` env).

The simulator (Python 3.10 `Robot_Vision` env) connects with multiprocessing.connection and sends
observations in the MolmoBot real-robot format; the server returns one action per call (the policy
predicts 16-step chunks and executes 8 before re-planning, as in the released wrapper).

Usage: python molmobot_server.py --task_type pick_pnp|door_plus_open --checkpoint <dir> [--port 6011]
"""
import argparse
import logging
import time
from multiprocessing.connection import Listener

logging.basicConfig(level=logging.INFO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_type", default="pick_pnp", choices=["pick_pnp", "door_plus_open"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--port", type=int, default=6011)
    args = ap.parse_args()
    from olmo.eval.real_robot_molmobot_rby1_multitask import (MolmoBotRBY1DoorPlusOpenPolicyConfig,
                                                              MolmoBotRBY1MultitaskPolicy,
                                                              MolmoBotRBY1PickPnPPolicyConfig)
    cfg_cls = {"pick_pnp": MolmoBotRBY1PickPnPPolicyConfig, "door_plus_open": MolmoBotRBY1DoorPlusOpenPolicyConfig}
    policy = MolmoBotRBY1MultitaskPolicy(cfg_cls[args.task_type](checkpoint_path=args.checkpoint))
    t = time.time()
    policy.prepare_model()
    logging.info(f"model loaded in {time.time() - t:.1f}s")
    with Listener(("127.0.0.1", args.port), authkey=b"molmobot") as listener:
        print("READY", flush=True)
        while True:
            with listener.accept() as conn:
                while True:
                    try:
                        msg = conn.recv()
                    except EOFError:
                        break
                    if msg.get("cmd") == "shutdown":
                        return
                    if msg.get("cmd") == "reset":
                        policy.reset()
                        conn.send({"ok": True})
                        continue
                    t = time.perf_counter()
                    refresh = policy.buffer_index >= policy.execute_horizon or not policy.action_buffer
                    action = policy.inference_model(msg["obs"])
                    conn.send({"action": {k: v.tolist() for k, v in action.items()},
                               "ms": (time.perf_counter() - t) * 1000, "inferred": refresh})


if __name__ == "__main__":
    main()
