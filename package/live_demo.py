"""Live demo in the MuJoCo viewer window: the robot actually drives, maps, perceives and manipulates.

Usage (from the project folder):
    python package/live_demo.py                       # all demos at 2x real time
    python package/live_demo.py --demo scenario --speed 1
    python package/live_demo.py --demo scan nav vla --speed 3

Demos
    scan      autonomous scan: LiDAR SLAM map + object memory (YOLOE + RGB-D)
    nav       language commands ('go to Lab B', 'find the microscope', 'back to the lobby')
    scenario  lobby -> Lab A (door) -> detect -> dock -> SAM 2 + grasp candidates -> grasp & lift
    vla       fine-tuned SmolVLA closed loop ('pick up the reagent bottle')
Viewer: green = planned A* path, magenta disc = goal, blue arrow = SLAM pose estimate,
bottom-right = head camera, top-left = task state. Mouse: rotate / zoom; double-click a body to track it.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import navigation as N  # noqa: E402
import task_manager as T  # noqa: E402
from perception import Detector, Segmenter, W  # noqa: E402
from robot import SmartLab  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def demo_scan(lab, det, seg):
    lab.reset()
    tm = T.TaskManager(lab, det, seg)
    tm.scan_building()
    lab.viewer_caption = f"[DONE] scan: {len(tm.nav.memory.items)} objects in memory"
    lab.step(500)
    return tm


def demo_nav(lab, det, seg, memory=None):
    lab.reset()
    tm = T.TaskManager(lab, det, seg)
    if memory is not None:
        tm.nav.memory = memory
    cmds = ["실험실 B로 이동해줘", "현미경 찾아가", "로비로 돌아와"] if memory is not None and memory.items else \
        ["실험실 B로 이동해줘", "충전 위치로 가", "로비로 돌아와"]      # object queries need the scan's memory
    for cmd in cmds:
        tm.command(cmd)
        lab.step(300)
    return tm


def demo_scenario(lab, det, seg):
    lab.reset()
    tm = T.TaskManager(lab, det, seg)
    steps = T.integrated_scenario(tm, seg)
    ok = any(s.get("success") for s in steps if s["step"].startswith("grasp ("))
    lab.viewer_caption = f"[RESULT] grasp & lift: {'success' if ok else 'failed'}; transport: " + \
        ("object lost while backing off" if any("lost" in str(s.get("reason", "")) for s in steps) else "-")
    lab.step(1500)
    return steps


def demo_vla(lab, episodes=2, seed0=1000):
    import vla_smol as VS
    ck = ROOT / "runs/smolvla_rby1/checkpoints/last/pretrained_model"
    if not (ck / "model.safetensors").exists():
        print("SmolVLA checkpoint not found:", ck)
        return []
    runner = VS.SmolVLARunner(ck)
    runner.policy.config.n_action_steps = 10
    res = []
    lab.viewer_nav = None
    lab.viewer_path = lab.viewer_goal = None
    for i in range(episodes):
        VS.setup_episode(lab, np.random.default_rng(seed0 + i))
        r = VS.run_episode(lab, runner, steps=150)
        lab.viewer_caption = f"[VLA RESULT] lifted {r['object_dz_cm']:+.1f} cm, closest tip-cap {r['min_tip_to_cap_cm']} cm -> " \
                             f"{'success' if r['success'] else 'failed'}"
        lab.step(1000)
        res.append(r)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", nargs="+", default=["scenario", "scan", "nav", "vla"],
                    choices=["scan", "nav", "scenario", "vla"])
    ap.add_argument("--speed", type=float, default=2.0, help="playback rate vs real time")
    a = ap.parse_args()
    lab = SmartLab()
    lab.open_viewer(speed=a.speed)
    det, seg = Detector(W / "yoloe_lab_best.pt"), Segmenter()
    memory = None
    for d in a.demo:
        if lab.viewer is None:
            break
        if d == "scan":
            memory = demo_scan(lab, det, seg).nav.memory
        elif d == "nav":
            demo_nav(lab, det, seg, memory)
        elif d == "scenario":
            print(demo_scenario(lab, det, seg))
        elif d == "vla":
            print(demo_vla(lab))
    lab.viewer_caption = "[DONE] close the window to exit"
    while lab.viewer is not None and lab.viewer.is_running():
        lab.viewer.sync()
        time.sleep(0.05)


if __name__ == "__main__":
    main()
