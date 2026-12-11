"""Assisted grasping: geometric parallel-gripper grasp candidates from the segmented RGB-D point cloud,
candidate filtering (gripper width, collision with scene points / table, IK reachability) and execution
with damped-least-squares IK + joint position control (torso 3 DOF + arm 7 DOF).

This is classical IK/control, NOT a VLA policy. Success is judged from the physical state
(object lifted, finger contact) - nothing is teleported.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

GRIPPER_MAX = 0.072     # m, free gap between the finger-pad colliders when fully open
                        # (finger bodies 0.106 m apart, pad spheres r=0.015-0.016)
FINGER_LEN = 0.05
TORSO_IK = ["torso_1", "torso_2", "torso_3"]


def arm_joints(side):
    s = "right" if side == "r" else "left"
    return [f"{s}_arm_{i}" for i in range(7)]


@dataclass
class Grasp:
    pos: np.ndarray        # grasp centre (world)
    R: np.ndarray          # gripper frame: x = closing axis, z = -approach
    kind: str              # side / top
    width: float           # object width along the closing axis
    score: float = 0.0
    collision: int = 0
    ik_err: float = np.inf
    q: dict | None = None
    feasible: bool = False
    reason: str = ""

    @property
    def approach(self):
        return -self.R[:, 2]


def frame_from(approach, closing):
    z = -np.asarray(approach, float)
    z /= np.linalg.norm(z)
    x = np.asarray(closing, float) - np.dot(closing, z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


# ---------------------------------------------------------------------- candidates
def object_geometry(obj_pts, scene_pts):
    """Estimate support height, object top, centre and horizontal extent from point clouds."""
    c = np.median(obj_pts, axis=0)
    near = scene_pts[np.linalg.norm(scene_pts[:, :2] - c[:2], axis=1) < 0.35]
    below = near[near[:, 2] < np.percentile(obj_pts[:, 2], 10) + 0.01]
    table_z = float(np.percentile(below[:, 2], 90)) if len(below) > 20 else float(obj_pts[:, 2].min())
    top = float(np.percentile(obj_pts[:, 2], 98))
    return {"center_xy": c[:2], "table_z": table_z, "top": top, "height": top - table_z}


def _width(pts, cdir, z_lo, z_hi):
    sl = pts[(pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)]
    if len(sl) < 15:
        sl = pts
    proj = sl[:, :2] @ cdir[:2]
    return float(np.percentile(proj, 98) - np.percentile(proj, 2))


def generate_candidates(obj_pts, scene_pts, robot_xy, center=None):
    g = object_geometry(obj_pts, scene_pts)
    cxy = np.asarray(center[:2]) if center is not None else g["center_xy"]
    view = cxy - np.asarray(robot_xy)
    base = math.atan2(view[1], view[0])
    cands = []
    for dphi in np.radians([-50, -25, 0, 25, 50]):
        a = np.array([math.cos(base + dphi), math.sin(base + dphi), 0.0])
        cdir = np.cross(a, [0, 0, 1.0])
        for hf in (0.45, 0.7):
            z = g["table_z"] + max(hf * g["height"], 0.035)
            width = _width(obj_pts, cdir, z - 0.02, z + 0.02)
            cands.append(Grasp(np.array([cxy[0], cxy[1], z]), frame_from(a, cdir), "side", width))
    for yaw in np.radians([0, 45, 90, 135]):
        cdir = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        # approach from above, slightly tilted towards the robot for reachability; grasp the top part (neck/cap)
        a = np.array([0, 0, -1.0]) + 0.35 * np.array([*(view / np.linalg.norm(view)), 0])
        depth = min(0.02, 0.3 * g["height"])   # finger pads are short (palm collider sits ~2.3 cm above them)
        z = g["top"] - depth
        width = _width(obj_pts, cdir, g["top"] - 0.04, g["top"])
        cands.append(Grasp(np.array([cxy[0], cxy[1], z]), frame_from(a, cdir), "top", width))
    return cands, g


def finger_collisions(gr: Grasp, scene_pts, obj_mask_pts, table_z):
    """Count scene points (excluding the object) inside the two finger volumes and check the table."""
    x, a = gr.R[:, 0], gr.approach
    half = 0.5 * min(gr.width + 0.03, GRIPPER_MAX)
    others = scene_pts
    n = 0
    for s in (-1, 1):
        fc = gr.pos + s * (half + 0.01) * x - 0.5 * FINGER_LEN * a * 0  # finger centre at grasp depth
        d = others - fc
        inside = (np.abs(d @ x) < 0.012) & (np.abs(d @ gr.R[:, 1]) < 0.015) & (np.abs(d @ a) < FINGER_LEN / 2)
        n += int(inside.sum())
    tip_z = gr.pos[2] + 0.5 * FINGER_LEN * min(a[2], 0) - 0.012
    return n, bool(tip_z < table_z + 0.005)


# ---------------------------------------------------------------------- IK
class IK:
    def __init__(self, lab, side="r"):
        self.lab, self.side = lab, side
        m = lab.model
        self.m = m
        self.d = mujoco.MjData(m)
        self.site = m.site(f"grip_{side}").id
        self.joints = TORSO_IK + arm_joints(side)
        self.jid = [m.joint(j).id for j in self.joints]
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.jid])
        self.dadr = np.array([m.jnt_dofadr[j] for j in self.jid])
        self.lo = np.array([m.jnt_range[j][0] for j in self.jid])
        self.hi = np.array([m.jnt_range[j][1] for j in self.jid])
        self.act = {}
        for a in range(m.nu):
            if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
                self.act[m.actuator_trnid[a, 0]] = a

    def solve(self, pos, R, q0=None, iters=250, w_rot=0.4, damping=0.05, torso_rest=None):
        m, d = self.m, self.d
        d.qpos[:] = self.lab.data.qpos
        if q0 is not None:
            d.qpos[self.qadr] = q0
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        q_rest = d.qpos[self.qadr].copy()
        if torso_rest is not None:
            q_rest[:3] = torso_rest
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            sp = d.site_xpos[self.site]
            Rc = d.site_xmat[self.site].reshape(3, 3)
            ep = pos - sp
            er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            if np.linalg.norm(ep) < 2e-3 and np.linalg.norm(er) < 0.02:
                break
            mujoco.mj_jacSite(m, d, jacp, jacr, self.site)
            J = np.vstack([jacp[:, self.dadr], w_rot * jacr[:, self.dadr]])
            e = np.concatenate([ep, w_rot * er])
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
            # null-space: keep the torso near its current posture
            N = np.eye(len(dq)) - np.linalg.pinv(J) @ J
            pull = np.zeros(len(dq))
            pull[:3] = (0.3 if torso_rest is not None else 0.1) * (q_rest[:3] - d.qpos[self.qadr[:3]])
            dq = dq + N @ pull
            q = np.clip(d.qpos[self.qadr] + np.clip(dq, -0.2, 0.2), self.lo + 1e-3, self.hi - 1e-3)
            d.qpos[self.qadr] = q
        mujoco.mj_kinematics(m, d)
        sp = d.site_xpos[self.site]
        Rc = d.site_xmat[self.site].reshape(3, 3)
        err_p = float(np.linalg.norm(pos - sp))
        err_r = float(np.linalg.norm(0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))))
        return d.qpos[self.qadr].copy(), err_p, err_r

    # execution on the real simulation (position servos)
    def move(self, q_target, duration=2.0, callback=None, every=25):
        lab = self.lab
        q_start = np.array([lab.data.ctrl[self.act[j]] for j in self.jid])
        n = int(duration / lab.model.opt.timestep)
        for i in range(n):
            s = (i + 1) / n
            s = s * s * (3 - 2 * s)
            q = q_start + s * (q_target - q_start)
            for j, v in zip(self.jid, q):
                lab.data.ctrl[self.act[j]] = v
            lab.drive(0, 0)
            lab.step()
            if callback is not None and i % every == 0:
                callback(lab)
        lab.step(150)

    def gripper(self, open_: bool, duration=0.8, callback=None):
        a = self.lab.act[f"{'right' if self.side == 'r' else 'left'}_finger_act"]
        self.lab.data.ctrl[a] = -0.05 if open_ else 0.0
        n = int(duration / self.lab.model.opt.timestep)
        for i in range(n):
            self.lab.step()
            if callback is not None and i % 25 == 0:
                callback(self.lab)


def body_collisions(lab, ik: "IK", q, allow_hand=False):
    """Robot-environment contacts at an IK posture (kinematic check on a scratch MjData)."""
    m, d = lab.model, ik.d
    d.qpos[:] = lab.data.qpos
    d.qpos[ik.qadr] = q
    mujoco.mj_forward(m, d)
    hand = {m.body(n).id for n in (f"ee_finger_{ik.side}1", f"ee_finger_{ik.side}2",
                                   f"EE_BODY_{ik.side.upper()}")}
    skip = {m.body(n).id for n in ("base", "wheel_l", "wheel_r")}
    hits = set()
    for i in range(d.ncon):
        g1, g2 = d.contact[i].geom1, d.contact[i].geom2
        o1, o2 = lab.geom_obj[g1], lab.geom_obj[g2]
        if (o1 == -1) == (o2 == -1):
            continue
        rg = g1 if o1 == -1 else g2
        rb = m.geom_bodyid[rg]
        if rb in skip or (allow_hand and rb in hand):
            continue
        hits.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, rb))
    return sorted(hits)


def evaluate_candidates(lab, cands, geom, scene_pts, side="r"):
    ik = IK(lab, side)
    q_prev = None
    for gr in cands:
        if gr.width > GRIPPER_MAX - 0.012:
            gr.reason = f"too wide ({gr.width * 100:.1f} cm)"
            continue
        gr.collision, table_hit = finger_collisions(gr, scene_pts, None, geom["table_z"])
        if table_hit:
            gr.reason = "fingers hit the table"
            continue
        pre = gr.pos - 0.12 * gr.approach
        q_pre, ep0, er0 = ik.solve(pre, gr.R)
        q, ep, er = ik.solve(gr.pos, gr.R, q0=q_pre)
        gr.ik_err = ep
        gr.q = {"pre": q_pre, "grasp": q}
        if ep > 0.012 or er > 0.08 or ep0 > 0.02:
            gr.reason = f"unreachable (IK err {ep * 100:.1f} cm)"
            continue
        if gr.collision > 3:
            gr.reason = f"finger/scene collision ({gr.collision} pts)"
            continue
        hits = body_collisions(lab, ik, q_pre) + body_collisions(lab, ik, q, allow_hand=True)
        if hits:
            gr.reason = "robot body collision: " + ", ".join(sorted(set(hits)))
            continue
        gr.feasible = True
        margin = (GRIPPER_MAX - gr.width) / GRIPPER_MAX
        frontal = abs(float(np.dot(gr.approach[:2], gr.R[:2, 0]))) if gr.kind == "side" else 0.0
        gr.score = 1.0 + margin - 3 * ep - 0.02 * gr.collision + (0.15 if gr.kind == "side" else 0.0) - 0.1 * frontal
        gr.reason = "ok"
    return sorted(cands, key=lambda g: (-g.feasible, -g.score))


def _cartesian(ik, start_pos, end_pos, R, q_seed, steps=6, duration=1.8, callback=None, correct=2):
    """Straight-line end-effector motion through IK waypoints. At the end, the residual servo error is
    measured with forward kinematics of the joint encoders and compensated (closed-loop correction)."""
    q = q_seed
    errs = []
    for k in range(1, steps + 1):
        p = start_pos + (end_pos - start_pos) * k / steps
        q, ep, _ = ik.solve(p, R, q0=q, iters=120)
        errs.append(ep)
        ik.move(q, duration / steps, callback)
    goal = np.asarray(end_pos, float)
    tgt = goal.copy()
    for _ in range(correct):
        actual = ik.lab.data.site(f"grip_{ik.side}").xpos.copy()
        err = goal - actual
        if np.linalg.norm(err) < 0.003:
            break
        tgt = tgt + err
        q, ep, _ = ik.solve(tgt, R, q0=q, iters=120)
        ik.move(q, 0.4, callback)
    final = float(np.linalg.norm(goal - ik.lab.data.site(f"grip_{ik.side}").xpos))
    return q, final


def execute_grasp(lab, gr: Grasp, side="r", obj_body=None, callback=None, lift=0.12):
    """Pre-grasp -> straight-line approach -> close -> straight-line lift.
    Success is judged from the physical state (object raised and touching the fingers)."""
    ik = IK(lab, side)
    z0 = lab.data.body(obj_body).xpos[2] if obj_body else None
    ik.gripper(True, callback=callback)
    pre = gr.pos - 0.12 * gr.approach
    ik.move(gr.q["pre"], 2.5, callback)
    q, e_app = _cartesian(ik, pre, gr.pos, gr.R, gr.q["pre"], callback=callback)
    ik.gripper(False, 2.0, callback)   # slow close so the second finger arrives before the object is pushed
    q, e_lift = _cartesian(ik, gr.pos, gr.pos + np.array([0, 0, lift]), gr.R, q, steps=5, duration=2.0,
                           callback=callback)
    lab.step(300)
    res = {"approach_err_cm": round(e_app * 100, 2), "lift_err_cm": round(e_lift * 100, 2),
           "ft_force_N": np.round(lab.wrist_ft(side)[:3], 2).tolist()}
    if obj_body:
        z1 = lab.data.body(obj_body).xpos[2]
        contact = finger_contact(lab, side, obj_body)
        res.update({"object_dz_cm": round(float(100 * (z1 - z0)), 1), "finger_contact": contact,
                    "success": bool(z1 - z0 > 0.05 and contact)})
    return res


def finger_contact(lab, side, obj_body):
    m, d = lab.model, lab.data
    fingers = {m.body(f"ee_finger_{side}1").id, m.body(f"ee_finger_{side}2").id}
    ob = m.body(obj_body).id
    for i in range(d.ncon):
        b1, b2 = m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]
        if (b1 in fingers and b2 == ob) or (b2 in fingers and b1 == ob):
            return True
    return False


def release_and_home(lab, side="r", callback=None, home=None):
    ik = IK(lab, side)
    ik.gripper(True, callback=callback)
    if home is not None:
        ik.move(home, 2.5, callback)


# ---------------------------------------------------------------------- end-to-end assist pipeline
BENCH_EDGE_GAP = 0.12     # m between the base front and the bench edge when grasping
BASE_FRONT = 0.304        # m, base collider front from the base origin


def stand_pose_for(bench_xy, target_xy, side="r", bench_half_y=0.47):
    """Base pose on the north side of a bench, the grasping shoulder aligned with the target."""
    shoulder = 0.22 if side == "r" else -0.22
    y = bench_xy[1] + bench_half_y + BENCH_EDGE_GAP + BASE_FRONT
    return (target_xy[0] + shoulder, y, -math.pi / 2)


def assist_from_box(lab, seg, rgb, depth, box, side="r", cam="head_rgbd"):
    """User drag box -> SAM 2 mask -> point cloud -> ranked grasp candidates."""
    from perception import backproject, localize
    K = lab.camera_intrinsics(cam)
    cp, cR = lab.camera_pose(cam)
    mask = seg(rgb, box=box)
    loc = localize(mask, depth, K, cp, cR)
    obj = backproject(depth, K, cp, cR, mask)
    scene = backproject(depth, K, cp, cR, ~mask, stride=2)
    scene = scene[np.linalg.norm(scene[:, :2] - loc["center"][:2], axis=1) < 0.5]
    cands, geom = generate_candidates(obj, scene, lab.gt_pose()[:2], center=loc["center"])
    cands = evaluate_candidates(lab, cands, geom, scene, side)
    return {"mask": mask, "loc": loc, "obj_pts": obj, "scene_pts": scene, "cands": cands, "geom": geom}


# ---------------------------------------------------------------------- carry / place
def to_carry_pose(lab, side="r", callback=None, forward=0.40, height=1.15, steps=10):
    """Bring the grasped object close to the body along a straight Cartesian path while the IK null space
    straightens the torso (keeps the tool orientation, avoids swinging the object)."""
    ik = IK(lab, side)
    R = lab.data.site(f"grip_{side}").xmat.reshape(3, 3).copy()
    start = lab.data.site(f"grip_{side}").xpos.copy()
    x, y, yaw = lab.gt_pose()
    f = np.array([math.cos(yaw), math.sin(yaw), 0])
    r = np.array([math.sin(yaw), -math.cos(yaw), 0])   # robot's right
    lat = 0.22 if side == "r" else -0.22
    goal = np.array([x, y, 0]) + forward * f + lat * r + np.array([0, 0, height])
    q = np.array([lab.data.ctrl[ik.act[j]] for j in ik.jid])
    for k in range(1, steps + 1):
        p = start + (goal - start) * k / steps
        q, ep, _ = ik.solve(p, R, q0=q, iters=150, torso_rest=np.zeros(3))
        ik.move(q, 0.35, callback)
    lab.step(250)
    return float(np.linalg.norm(lab.data.site(f"grip_{side}").xpos - goal))


def place(lab, target_xy, table_z, grasp_height, side="r", callback=None, R=None):
    """Lower the held object onto the table at target_xy, open, retreat. grasp_height = grip-site height
    above the object's bottom when it was picked."""
    ik = IK(lab, side)
    if R is None:
        R = lab.data.site(f"grip_{side}").xmat.reshape(3, 3).copy()
    above = np.array([target_xy[0], target_xy[1], table_z + grasp_height + 0.10])
    down = np.array([target_xy[0], target_xy[1], table_z + grasp_height + 0.008])
    q0 = np.array([lab.data.ctrl[ik.act[j]] for j in ik.jid])
    q, ep, er = ik.solve(above, R, q0=q0, iters=300)
    if ep > 0.02:
        return {"placed": False, "reason": f"place pose unreachable ({ep * 100:.1f} cm)"}
    ik.move(q, 2.5, callback)
    q, e_down = _cartesian(ik, above, down, R, q, steps=5, duration=2.0, callback=callback)
    ik.gripper(True, 1.0, callback)
    q, _ = _cartesian(ik, down, down + np.array([0, 0, 0.12]), R, q, steps=4, duration=1.5, callback=callback)
    lab.step(300)
    return {"placed": True, "down_err_cm": round(e_down * 100, 2)}


def object_upright_on(lab, body, table_z, tol=0.02):
    R = lab.data.body(body).xmat.reshape(3, 3)
    z = lab.data.body(body).xpos[2]
    return bool(R[2, 2] > 0.95 and abs(z - table_z) < tol), float(z), float(R[2, 2])
