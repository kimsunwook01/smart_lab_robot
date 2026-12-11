"""Vision-Language-Action: MolmoBot-RBY1Multitask (Molmo2-4B based, Allen AI) driving the simulated RB-Y1.

* The released policy runs unchanged in its own Python 3.11 env (third_party/molmobot_server.py) and is
  queried over a local socket at 10 Hz (policy_dt 100 ms, as in the released RB-Y1 eval config).
* Observation = 3 RGB cameras [wrist_r, head, wrist_l] + 22-D state [base x,y,yaw (SLAM/odometry),
  left arm 7, left gripper 1, right arm 7, right gripper 1, torso joints 1-3] + language instruction.
* Action = 20-D [base delta x,y,yaw, left arm delta 7, left gripper abs, right arm delta 7,
  right gripper abs, torso height]. Arm deltas -> joint position targets, gripper +-100 -> close/open,
  base delta -> differential drive (lateral component cannot be executed by the RB-Y1 A wheels and is
  dropped), torso-height command is not mapped (torso held) because its height->6-joint map lives in
  MolmoSpaces, which is not installed.
Zero-shot: no fine-tuning on this scene. Every action executed here comes from the policy.
"""
from __future__ import annotations

import math
import os
import subprocess
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MOLMO_PY = Path.home() / "micromamba/envs/molmobot/bin/python"
CKPT = ROOT / "weights/molmobot/MolmoBot-RBY1Multitask"
SERVER = ROOT / "third_party/molmobot_server.py"
POLICY_DT = 0.1


class MolmoBotClient:
    def __init__(self, task_type="pick_pnp", port=6011, start=True, timeout=300):
        self.port, self.proc = port, None
        if start:
            env = dict(os.environ, PYTHONPATH=str(ROOT / "third_party/MolmoBot"))
            self.log = open(ROOT / f"outputs/vla/server_{task_type}.log", "w")
            self.proc = subprocess.Popen([str(MOLMO_PY), str(SERVER), "--task_type", task_type, "--checkpoint", str(CKPT),
                                          "--port", str(port)], cwd=ROOT / "third_party/MolmoBot", env=env,
                                         stdout=self.log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while True:
            try:
                self.conn = Client(("127.0.0.1", port), authkey=b"molmobot")
                break
            except (ConnectionRefusedError, OSError):
                if self.proc is not None and self.proc.poll() is not None:
                    raise RuntimeError("MolmoBot server exited, see outputs/vla/server_*.log")
                if time.time() - t0 > timeout:
                    raise TimeoutError("MolmoBot server did not start")
                time.sleep(1.0)
        self.load_s = time.time() - t0

    def reset(self):
        self.conn.send({"cmd": "reset"})
        return self.conn.recv()

    def act(self, obs):
        self.conn.send({"obs": obs})
        r = self.conn.recv()
        return {k: np.array(v, np.float32) for k, v in r["action"].items()}, r["ms"], r["inferred"]

    def close(self):
        try:
            self.conn.send({"cmd": "shutdown"})
        except Exception:
            pass
        if self.proc is not None:
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def _q(lab, names):
    return np.array([lab.data.joint(n).qpos[0] for n in names], np.float32)


ARM = {s: [f"{s}_arm_{i}" for i in range(7)] for s in ("left", "right")}


def observation(lab, task, base_pose, cams=(("wrist_camera_r", "wrist_r", 640, 480), ("head_camera", "head_rgbd", 1024, 576),
                                            ("wrist_camera_l", "wrist_l", 640, 480))):
    obs = {k: lab.render(c, w, h) for k, c, w, h in cams}
    obs["qpos"] = {
        "base": np.asarray(base_pose, np.float32),
        "left_arm": _q(lab, ARM["left"]), "left_gripper": _q(lab, ["gripper_finger_l1", "gripper_finger_l2"]),
        "right_arm": _q(lab, ARM["right"]), "right_gripper": _q(lab, ["gripper_finger_r1", "gripper_finger_r2"]),
        "torso": _q(lab, [f"torso_{i}" for i in range(6)]),
    }
    obs["task"] = task
    return obs


def apply_action(lab, action, nav=None, callback=None):
    """Execute one 100 ms policy step on the simulated robot."""
    d = lab.data
    for side in ("left", "right"):
        q = _q(lab, ARM[side])
        tgt = q + action[f"{side}_arm"]
        for i, j in enumerate(ARM[side]):
            a = lab.model.actuator(f"{side}_arm_{i + 1}_act").id
            lo, hi = lab.model.actuator_ctrlrange[a]
            d.ctrl[a] = float(np.clip(tgt[i], lo, hi))
        d.ctrl[lab.act[f"{side}_finger_act"]] = 0.0 if action[f"{side}_gripper"][0] > 0 else -0.05
    dx, dy, dth = [float(v) for v in action["base"]]
    _, _, yaw = lab.gt_pose() if nav is None else nav.base_pose()
    fwd = dx * math.cos(yaw) + dy * math.sin(yaw)          # lateral component not executable (diff drive)
    v, w = np.clip(fwd / POLICY_DT, -0.5, 0.5), np.clip(dth / POLICY_DT, -0.8, 0.8)
    n = int(POLICY_DT / lab.model.opt.timestep)
    for i in range(n):
        lab.drive(v, w, dt=lab.model.opt.timestep * 1)
        lab.step()
        if nav is not None and i % 10 == 0:
            nav._tick()
    if callback is not None:
        callback()


def run_episode(lab, client, task, steps=150, nav=None, target_body=None, record=None, log_every=10):
    """Closed-loop zero-shot rollout. Success (pick) = target lifted > 5 cm while touching a finger."""
    import manipulation as M
    client.reset()
    z0 = lab.data.body(target_body).xpos[2] if target_body else None
    log, lat = [], []
    for k in range(steps):
        lab.viewer_caption = f"[VLA MolmoBot zero-shot] '{task}'  step {k}/{steps}"
        base = nav.base_pose() if nav is not None else lab.gt_pose()
        with WideHead(lab):
            obs = observation(lab, task, base)
        action, ms, inferred = client.act(obs)
        if inferred:
            lat.append(ms)
        apply_action(lab, action, nav)
        if record is not None:
            record(k, obs, action)
        if k % log_every == 0:
            row = {"step": k, "base_delta": np.round(action["base"], 3).tolist(),
                   "r_arm_delta_norm": round(float(np.linalg.norm(action["right_arm"])), 3),
                   "l_arm_delta_norm": round(float(np.linalg.norm(action["left_arm"])), 3),
                   "r_grip": float(action["right_gripper"][0]), "l_grip": float(action["left_gripper"][0])}
            if target_body:
                row["obj_dz_cm"] = round(100 * float(lab.data.body(target_body).xpos[2] - z0), 1)
            log.append(row)
    res = {"steps": steps, "sim_s": round(steps * POLICY_DT, 1), "inference_ms_mean": round(float(np.mean(lat)), 1) if lat else None,
           "n_inferences": len(lat)}
    if target_body:
        dz = float(lab.data.body(target_body).xpos[2] - z0)
        contact = any(M.finger_contact(lab, s, target_body) for s in ("r", "l"))
        res.update({"object_dz_cm": round(100 * dz, 1), "finger_contact": contact,
                    "success": bool(dz > 0.05 and contact)})
    return res, log


def ready_pose(lab, height=0.28, forward=0.55, lateral=0.25):
    """Pre-manipulation posture (both grippers above the work surface, pointing down, wrist cameras on the
    workspace) - closer to the MolmoBot training distribution than the compact carry pose."""
    import manipulation as M
    x, y, yaw = lab.gt_pose()
    f = np.array([math.cos(yaw), math.sin(yaw), 0])
    r = np.array([math.sin(yaw), -math.cos(yaw), 0])
    for side, sgn in (("r", 1), ("l", -1)):
        ik = M.IK(lab, side)
        p = np.array([x, y, 0]) + forward * f + sgn * lateral * r + np.array([0, 0, 0.79 + height])
        R = M.frame_from(np.array([0, 0, -1.0]) + 0.25 * f, -r)
        q, e, _ = ik.solve(p, R, iters=300)
        q[:3] = np.array([lab.data.ctrl[ik.act[j]] for j in ik.jid])[:3] if side == "l" else q[:3]
        ik.move(q, 1.5)
    lab.step(300)


class WideHead:
    """Temporarily widen the head camera FOV (GoPro-like) for policy observations."""

    def __init__(self, lab, fovy=90.0):
        self.lab, self.fovy = lab, fovy

    def __enter__(self):
        cid = self.lab.model.camera("head_rgbd").id
        self.old = float(self.lab.model.cam_fovy[cid])
        self.lab.model.cam_fovy[cid] = self.fovy

    def __exit__(self, *a):
        self.lab.model.cam_fovy[self.lab.model.camera("head_rgbd").id] = self.old


def free_door(lab, door):
    """Disable the scripted door opener so that only robot contact can move the door (VLA door test)."""
    a = lab.act[f"{door}_opener"]
    lab.model.actuator_gainprm[a, 0] = 0.0
    lab.model.actuator_biasprm[a, :3] = 0.0


def handle_point_prompt(lab, door="door_a"):
    """Door lever position (map knowledge) projected into the (wide) head image -> MolmoBot point prompt."""
    import scene
    from visualization import project
    hx, hy = scene.DOORS[door]["hinge"]
    d = scene.DOORS[door]
    corridor_side = 1.0 if d["room"] == "lab_a" else -1.0      # outer lever faces the corridor
    p = np.array([hx + 0.06 * corridor_side, hy + d["dir"] * (d["width"] - 0.19), 1.0])
    with WideHead(lab):
        K = lab.camera_intrinsics("head_rgbd", 1024, 576)
        pos, R = lab.camera_pose("head_rgbd")
        (u, v), = project(p, K, pos, R)[0]
    return {"door handle": {"head_camera": {"points": np.array([[u / 1024, v / 576]], np.float32),
                                            "num_points": np.array([1])}}}


def run_door_episode(lab, client, door="door_a", steps=150, task="open the door"):
    client.reset()
    pts = handle_point_prompt(lab, door)
    log, lat = [], []
    for k in range(steps):
        with WideHead(lab):
            obs = observation(lab, task, lab.gt_pose())
        if k == 0:
            obs["object_image_points"] = pts
        action, ms, inferred = client.act(obs)
        if inferred:
            lat.append(ms)
        apply_action(lab, action)
        if k % 15 == 0:
            log.append({"step": k, "door_angle_deg": round(math.degrees(lab.door_angle(door)), 1),
                        "r_arm_delta_norm": round(float(np.linalg.norm(action["right_arm"])), 3),
                        "base_delta": np.round(action["base"], 3).tolist()})
    ang = math.degrees(lab.door_angle(door))
    return {"steps": steps, "door_angle_deg": round(ang, 1), "success": abs(ang) > 30,
            "inference_ms_mean": round(float(np.mean(lat)), 1) if lat else None,
            "point_prompt_uv": np.round(pts["door handle"]["head_camera"]["points"][0], 3).tolist()}, log
