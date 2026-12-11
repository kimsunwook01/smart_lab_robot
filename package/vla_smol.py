"""Light-weight VLA: SmolVLA (~450M, SmolVLM2 backbone + flow-matching action expert, LeRobot) fine-tuned
on demonstrations collected in this MuJoCo scene.

Task  : "pick up the reagent bottle" at the Lab A island bench (bottle position and robot stand pose randomised).
Obs   : head RGB + right-wrist RGB (320x240) + 11-D state [torso_1..3, right_arm_0..6, right finger].
Action: 11-D absolute joint targets at 10 Hz (same joints, gripper in [-0.05 (open), 0 (closed)]).
Demos : produced by the project's own perception + geometric grasp + IK pipeline (scripted expert);
        only physically successful episodes are kept (behaviour cloning of the expert).
At test time the VLA receives only images, state and the instruction - no detector, SAM 2 or IK.
"""
from __future__ import annotations

import math
import shutil
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets" / "vla_demos"
REPO = "local/rby1_pick_bottle"
TASK = "pick up the reagent bottle"
FPS = 10
JOINTS = ["torso_1", "torso_2", "torso_3"] + [f"right_arm_{i}" for i in range(7)] + ["gripper_finger_r1"]
ACTS = ["link2_act", "link3_act", "link4_act"] + [f"right_arm_{i + 1}_act" for i in range(7)] + ["right_finger_act"]
IMG = (240, 320)
TARGET = "bottle_dark_c"
REGION = ((2.3, 2.9), (6.42, 6.58))     # randomisation region of the target on the island bench


def state(lab):
    return np.array([lab.data.joint(j).qpos[0] for j in JOINTS], np.float32)


def action_now(lab):
    return np.array([lab.data.ctrl[lab.act[a]] for a in ACTS], np.float32)


def images(lab):
    return lab.render("head_rgbd", IMG[1], IMG[0]), lab.render("wrist_r", IMG[1], IMG[0])


def features():
    return {
        "observation.images.head": {"dtype": "image", "shape": (IMG[0], IMG[1], 3), "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "image", "shape": (IMG[0], IMG[1], 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (len(JOINTS),), "names": JOINTS},
        "action": {"dtype": "float32", "shape": (len(ACTS),), "names": ACTS},
    }


def setup_episode(lab, rng):
    """Randomise the target bottle and the stand pose; return the stand pose."""
    import manipulation as M
    lab.reset()
    q = lab.data.qpos
    a = lab.model.jnt_qposadr[lab.model.joint(f"{TARGET}_free").id]
    x, y = rng.uniform(*REGION[0]), rng.uniform(*REGION[1])
    # keep clear of the neighbouring objects
    for n in ("bottle_clear_a", "gallon_jug_a", "beaker_small"):
        p = lab.data.body(n).xpos[:2]
        if np.hypot(p[0] - x, p[1] - y) < 0.14:
            x = p[0] + 0.15 * np.sign(x - p[0] + 1e-6)
    q[a:a + 3] = [x, y, 0.789]
    yaw = rng.uniform(-math.pi, math.pi)
    q[a + 3:a + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    bxy = np.array(lab.objects["bench_a2"]["pos"][:2])
    sx, sy, syaw = M.stand_pose_for(bxy, (x, y))
    sx += rng.normal(0, 0.03)
    sy += rng.normal(0, 0.02)
    syaw += rng.normal(0, 0.03)
    lab.reset(pose=(sx, sy, syaw), head_tilt=0.9, settle=100)
    q = lab.data.qpos
    q[a:a + 3] = [x, y, 0.789]
    q[a + 3:a + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    lab.set_head(0.25, 0.9)
    lab.step(200)
    return (x, y)


def collect(n_success=40, max_attempts=120, seed=0):
    import manipulation as M
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from perception import Detector, Segmenter, W, localize
    from robot import SmartLab
    if DATA.exists():
        shutil.rmtree(DATA)
    ds = LeRobotDataset.create(REPO, FPS, features(), root=DATA, robot_type="rby1a", use_videos=False)
    lab = SmartLab()
    det, seg = Detector(W / "yoloe_lab_best.pt"), Segmenter()
    rng = np.random.default_rng(seed)
    stats = {"attempts": 0, "success": 0, "frames": 0}
    t0 = time.time()
    while stats["success"] < n_success and stats["attempts"] < max_attempts:
        stats["attempts"] += 1
        txy = setup_episode(lab, rng)
        o = lab.rgbd()
        K = lab.camera_intrinsics("head_rgbd")
        cp, cR = lab.camera_pose("head_rgbd")
        best = None
        for d in det(o["rgb"], conf=0.4):
            l = localize(d["mask"], o["depth"], K, cp, cR)
            if l is not None and np.hypot(*(l["center"][:2] - txy)) < 0.08:
                best = d
        if best is None:
            continue
        a = M.assist_from_box(lab, seg, o["rgb"], o["depth"], best["box"])
        feas = [c for c in a["cands"] if c.feasible]
        if not feas:
            continue
        frames = []
        nxt = [lab.data.time]

        def rec(_lab):
            if lab.data.time + 1e-9 >= nxt[0]:
                h, w = images(lab)
                frames.append((h, w, state(lab), action_now(lab)))
                nxt[0] += 1.0 / FPS
        rec(lab)
        res = M.execute_grasp(lab, feas[0], "r", obj_body=TARGET, callback=rec)
        for _ in range(5):      # hold the lifted object for 0.5 s
            lab.step(50)
            rec(lab)
        if not res.get("success"):
            continue
        # action at frame t = commanded joint targets at frame t+1 (what the controller is driving towards)
        for i in range(len(frames) - 1):
            h, w, s, _ = frames[i]
            ds.add_frame({"observation.images.head": h, "observation.images.wrist": w, "observation.state": s,
                          "action": frames[i + 1][3], "task": TASK})
        ds.save_episode()
        stats["success"] += 1
        stats["frames"] += len(frames) - 1
        print(f"[{time.time() - t0:5.0f}s] attempts {stats['attempts']} success {stats['success']} frames {stats['frames']}",
              flush=True)
    ds.finalize()
    return stats


# ---------------------------------------------------------------------- inference
class SmolVLARunner:
    def __init__(self, ckpt, device="cuda"):
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        self.torch = torch
        self.policy = SmolVLAPolicy.from_pretrained(str(ckpt)).to(device).eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=str(ckpt),
                                                       preprocessor_overrides={"device_processor": {"device": device}})
        self.device = device

    def reset(self):
        self.policy.reset()

    def act(self, lab, task=TASK):
        torch = self.torch
        h, w = images(lab)
        batch = {"observation.state": torch.from_numpy(state(lab)), "task": task,
                 "observation.images.head": torch.from_numpy(h).permute(2, 0, 1).float() / 255,
                 "observation.images.wrist": torch.from_numpy(w).permute(2, 0, 1).float() / 255}
        batch = self.pre(batch)
        with torch.inference_mode():
            a = self.policy.select_action(batch)
        return self.post(a).cpu().numpy().reshape(-1)


def run_episode(lab, runner, steps=110, callback=None):
    """Closed loop at 10 Hz: every joint target comes from the VLA."""
    import manipulation as M
    runner.reset()
    z0 = lab.data.body(TARGET).xpos[2]
    top = float(lab.objects[TARGET]["size"][2])
    t_inf = []
    min_d, closed_at = 9.0, None
    for k in range(steps):
        lab.viewer_caption = f"[VLA SmolVLA] '{TASK}'  step {k}/{steps} (10 Hz, every joint target from the policy)"
        t = time.perf_counter()
        a = runner.act(lab)
        t_inf.append((time.perf_counter() - t) * 1000)
        for name, v in zip(ACTS, a):
            i = lab.act[name]
            lo, hi = lab.model.actuator_ctrlrange[i]
            lab.data.ctrl[i] = float(np.clip(v, lo, hi))
        for _ in range(int(1.0 / FPS / lab.model.opt.timestep)):
            lab.step()
        tip = lab.data.site("grip_r").xpos
        cap = lab.data.body(TARGET).xpos + np.array([0, 0, top - 0.02])
        min_d = min(min_d, float(np.linalg.norm(tip - cap)))
        if closed_at is None and lab.data.ctrl[lab.act["right_finger_act"]] > -0.01 and k > 10:
            closed_at = round(k / FPS, 1)
        if callback is not None:
            callback(lab, k)
    dz = float(lab.data.body(TARGET).xpos[2] - z0)
    contact = M.finger_contact(lab, "r", TARGET)
    return {"object_dz_cm": round(100 * dz, 1), "finger_contact": contact, "success": bool(dz > 0.05 and contact),
            "min_tip_to_cap_cm": round(100 * min_d, 1), "gripper_closed_at_s": closed_at,
            "latency_ms_median": round(float(np.median(t_inf)), 1), "latency_ms_max": round(float(np.max(t_inf)), 1)}


if __name__ == "__main__":
    import sys
    print(collect(int(sys.argv[1]) if len(sys.argv) > 1 else 40))
