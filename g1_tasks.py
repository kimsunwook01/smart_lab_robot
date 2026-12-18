"""G1 + Inspire task scenes and scripted controllers for g1_vla_test.ipynb (sections 8-10).

Every scene is built from the notebook's `build_g1(look, fixed_base, extras=(...))`: the functions here are
`extras` hooks that edit the MjSpec before it is compiled, plus controllers with the run_viewer signature
`controller(model, data)`, called once per 20 ms frame (10 physics steps of 2 ms).

  8  walking         walker_setup      + UnitreeWalker / ScriptedWalk
                     Unitree unitree_rl_gym G1 walking policy (deploy/pre_train/g1/motion.pt, BSD-3-Clause)
  9  pick and place  pick_scene_setup  + WaypointScript(pick_place_waypoints)      YCB objects (CC BY 4.0)
  10 lever handle    door_scene_setup  + WaypointScript(door_waypoints)            robosuite door_lock.xml (MIT)

Manipulation keeps the pelvis fixed (no balance controller while the arm works) and moves the right arm with
damped least-squares IK on a scratch MjData; the left arm rests.
"""
import urllib.request
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------------------------------------------
# Walking: Unitree unitree_rl_gym G1 policy (deploy/pre_train/g1/motion.pt), deploy_mujoco/configs/g1.yaml
# ---------------------------------------------------------------------------------------------------------------
WALK_DIR = ROOT / "weights/unitree_g1_walk"
WALK_URL = "https://raw.githubusercontent.com/unitreerobotics/unitree_rl_gym/main/deploy/pre_train/g1/motion.pt"
LEGS = [f"{s}_{j}_joint" for s in ("left", "right")
        for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
LEG_KP = [100, 100, 100, 150, 40, 40] * 2
LEG_KD = [2, 2, 2, 4, 2, 2] * 2
LEG_TAU = [88, 88, 88, 139, 50, 50] * 2           # actuatorfrcrange in Unitree's g1_12dof.xml
LEG_DEFAULT = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2, np.float32)
# Upper body while walking: the policy was trained with the torso and arms welded to the pelvis, so hold them
# stiffly in a relaxed pose (arms slightly away from the thighs so the Inspire hands do not hit the legs).
WALK_UPPER = {"waist_yaw": 0.0, "waist_roll": 0.0, "waist_pitch": 0.0,
              "left_shoulder_pitch": 0.2, "left_shoulder_roll": 0.25, "left_elbow": 0.6,
              "right_shoulder_pitch": 0.2, "right_shoulder_roll": -0.25, "right_elbow": 0.6}
FOOT_POINTS = [(-0.05, 0.025, -0.03), (-0.05, -0.025, -0.03), (0.12, 0.03, -0.03), (0.12, -0.03, -0.03)]


def walker_setup(spec):
    """extras hook for build_g1(fixed_base=False): make the model match Unitree's sim2sim setup.
    - leg joints: damping 0.001, armature 0.01, frictionloss 0.1; leg actuators = the policy's PD gains
    - feet collide through 4 small spheres each (as in g1_12dof.xml), not through the foot meshes
    - no gravity compensation (the policy expects the real mass), stiffer arm/waist hold"""
    for b in spec.bodies:
        b.gravcomp = 0.0
    for j in spec.joints:
        if j.name in LEGS:
            j.damping, j.armature, j.frictionloss = 0.001, 0.01, 0.1
    for a in spec.actuators:
        jn = a.target
        if jn in LEGS:
            i = LEGS.index(jn)
            a.set_to_position(kp=LEG_KP[i], kv=LEG_KD[i])
            a.forcerange = [-LEG_TAU[i], LEG_TAU[i]]
            a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        elif any(k in jn for k in ("waist", "shoulder", "elbow", "wrist")):
            a.set_to_position(kp=200 if "waist" in jn else 100, kv=5 if "waist" in jn else 3)
    for side in ("left", "right"):
        foot = spec.body(f"{side}_ankle_roll_link")
        for g in foot.geoms:
            if g.contype != 0:
                g.contype = g.conaffinity = 0           # drop the foot mesh collision
        for k, p in enumerate(FOOT_POINTS):
            foot.add_geom(name=f"{side}_foot_pt{k}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0], pos=p,
                          rgba=[0.2, 0.2, 0.2, 1], group=3, friction=[1.0, 0.005, 0.0001])


def gravity_orientation(q):
    w, x, y, z = q
    return np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)], np.float32)


def load_walk_policy():
    import torch
    # A 47 -> 12 MLP at 50 Hz: one thread. The default thread pool busy-waits on every core between calls and
    # starves MuJoCo/numpy in the same process (seen as a Jupyter kernel crawling at 400 % CPU).
    torch.set_num_threads(1)
    path = WALK_DIR / "motion.pt"
    if not path.exists():
        WALK_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(WALK_URL, path)
    return torch.jit.load(str(path), map_location="cpu").eval()


class UnitreeWalker:
    """50 Hz walking controller. `cmd` = (vx [m/s], vy [m/s], yaw rate [rad/s]) in the pelvis frame.
    Call once per 20 ms (run_viewer does). Arms/waist are held at `upper` unless `hold_upper=False`."""

    period, ang_vel_scale, dof_vel_scale, action_scale = 0.8, 0.25, 0.05, 0.25
    cmd_scale = np.array([2.0, 2.0, 0.25], np.float32)

    def __init__(self, model, policy=None, upper=WALK_UPPER, hold_upper=True):
        import torch
        self.torch = torch
        self.policy = policy or load_walk_policy()
        self.qadr = np.array([model.joint(n).qposadr[0] for n in LEGS])
        self.vadr = np.array([model.joint(n).dofadr[0] for n in LEGS])
        self.act = np.array([model.actuator(n.replace("_joint", "")).id for n in LEGS])
        self.base_q = model.joint("floating_base").qposadr[0]
        self.base_v = model.joint("floating_base").dofadr[0]
        self.upper = {model.actuator(k).id: v for k, v in upper.items()} if hold_upper else {}
        self.cmd = np.zeros(3, np.float32)
        self.action = np.zeros(12, np.float32)
        self.t0 = None

    def reset_pose(self, model, data):
        """Stand on the default leg angles (call after mj_resetData, before the first step)."""
        data.qpos[self.qadr] = LEG_DEFAULT
        data.qpos[self.base_q + 2] = 0.78
        for i, v in self.upper.items():
            data.qpos[model.jnt_qposadr[model.actuator_trnid[i, 0]]] = v
        mujoco.mj_forward(model, data)

    def obs(self, data):
        if self.t0 is None:
            self.t0 = data.time
        q = data.qpos[self.base_q + 3:self.base_q + 7]
        w = data.qvel[self.base_v + 3:self.base_v + 6]
        ph = ((data.time - self.t0) % self.period) / self.period
        return np.concatenate([w * self.ang_vel_scale, gravity_orientation(q), self.cmd * self.cmd_scale,
                               data.qpos[self.qadr] - LEG_DEFAULT, data.qvel[self.vadr] * self.dof_vel_scale,
                               self.action, [np.sin(2 * np.pi * ph), np.cos(2 * np.pi * ph)]]).astype(np.float32)

    def __call__(self, model, data):
        with self.torch.no_grad():
            self.action = self.policy(self.torch.from_numpy(self.obs(data))[None]).numpy()[0]
        data.ctrl[self.act] = self.action * self.action_scale + LEG_DEFAULT
        for i, v in self.upper.items():
            data.ctrl[i] = v

    def fallen(self, data):
        return data.qpos[self.base_q + 2] < 0.5


# (duration s, vx, vy, yaw rate, label)
WALK_SCRIPT = [(2.0, 0.0, 0.0, 0.0, "stand"),
               (4.0, 0.5, 0.0, 0.0, "forward"), (1.5, 0.0, 0.0, 0.0, "stop"),
               (4.0, -0.4, 0.0, 0.0, "backward"), (1.5, 0.0, 0.0, 0.0, "stop"),
               (4.0, 0.0, 0.4, 0.0, "left"), (1.5, 0.0, 0.0, 0.0, "stop"),
               (4.0, 0.0, -0.4, 0.0, "right"), (1.5, 0.0, 0.0, 0.0, "stop"),
               (5.0, 0.5, 0.0, 0.6, "forward + turn left"), (5.0, 0.5, 0.0, -0.6, "forward + turn right"),
               (2.0, 0.0, 0.0, 0.0, "stop")]


class ScriptedWalk:
    """run_viewer controller: plays WALK_SCRIPT (once, then stands) through a UnitreeWalker."""

    def __init__(self, walker, script=WALK_SCRIPT, verbose=True):
        self.walker, self.script, self.verbose = walker, script, verbose
        self.ends = np.cumsum([s[0] for s in script])
        self.seg, self.log = -1, []

    def __call__(self, model, data):
        k = int(np.searchsorted(self.ends, data.time, side="right"))
        if k >= len(self.script):
            self.walker.cmd[:] = 0
        else:
            self.walker.cmd[:] = self.script[k][1:4]
        if k != self.seg:
            self.seg = k
            base = data.qpos[self.walker.base_q:self.walker.base_q + 3]
            self.log.append((round(data.time, 2), self.script[k][4] if k < len(self.script) else "done",
                             np.round(base.copy(), 2)))
            if self.verbose:
                print(f"t={data.time:5.1f}s  {self.log[-1][1]:22s} pelvis {self.log[-1][2]}")
        self.walker(model, data)


# ---------------------------------------------------------------------------------------------------------------
# Arm IK and waypoint scripts (fixed-base G1, right arm)
# ---------------------------------------------------------------------------------------------------------------
RIGHT_ARM = [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                            "wrist_roll", "wrist_pitch", "wrist_yaw")]
LEFT_ARM = [n.replace("right_", "left_") for n in RIGHT_ARM]
# Right Inspire hand frame (R_hand_base_link): fingers point along local -y, the palm faces local -x and the
# thumb sits towards local -z. At the zero arm pose that is "handshake": fingers forward, palm facing +y.
HAND = "R_hand_base_link"
R_HANDSHAKE = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)    # world R of the hand at the zero pose
# Top grasp found by a grid search (approach from above, close, lift 12 cm) for the ~7.5 cm YCB apple/orange:
# palm down, hand turned 0.5 rad inwards, object centre 0.11 m along the fingers and 0.055 m below the palm.
GRASP_SITE = (-0.055, -0.11, 0.0)
# Rest pose for an arm that is not used: hanging, elbow bent, hand clear of the table and the thigh
ARM_REST = {"shoulder_pitch": 0.3, "shoulder_roll": 0.15, "shoulder_yaw": 0.0, "elbow": 1.0,
            "wrist_roll": 0.0, "wrist_pitch": 0.0, "wrist_yaw": 0.0}
INSPIRE_FINGERS = ["index_proximal", "middle_proximal", "ring_proximal", "pinky_proximal"]


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


R_TOP_GRASP = rot_z(0.5) @ rot_x(-np.pi / 2) @ R_HANDSHAKE


def add_hand_sites(spec):
    """extras hook: grasp/contact sites on the right hand (used as IK targets)."""
    hb = spec.body(HAND)
    hb.add_site(name="r_grasp", pos=list(GRASP_SITE), size=[0.008, 0, 0], rgba=[1, 0.2, 0.2, 0.0])


def grasp_contacts(spec):
    """extras helper: contact settings that let the Inspire fingers hold objects (elliptic friction cones,
    higher impratio, torsional friction on the right-hand collision geoms)."""
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    for b in spec.bodies:
        if b.name.startswith("R_"):
            for g in b.geoms:
                if g.contype:
                    g.condim, g.friction = 4, [1.5, 0.02, 0.002]


def set_hand(model, data, P, c):
    """Inspire hand closure -> actuator targets (same mapping as the notebook).
    c: closure in [0, 1] for the whole hand, or (fingers, thumb) to shape them separately."""
    cf, ct = (c, c) if np.ndim(c) == 0 else c
    for f in INSPIRE_FINGERS:
        data.ctrl[model.actuator(f"{P}_{f}").id] = 1.6 * cf
    data.ctrl[model.actuator(f"{P}_thumb_proximal_yaw").id] = 1.2 * min(1.0, 3 * ct)   # thumb swings in first
    data.ctrl[model.actuator(f"{P}_thumb_proximal_pitch").id] = 0.5 * ct


class ArmIK:
    """Damped least-squares IK for one arm on a scratch MjData (the simulation is not touched)."""

    def __init__(self, model, joints=RIGHT_ARM, site="r_grasp", body=HAND):
        self.m, self.d = model, mujoco.MjData(model)
        self.qadr = np.array([model.joint(j).qposadr[0] for j in joints])
        self.vadr = np.array([model.joint(j).dofadr[0] for j in joints])
        self.lo, self.hi = model.jnt_range[[model.joint(j).id for j in joints]].T
        self.site, self.body = model.site(site).id, model.body(body).id

    def _solve1(self, pos, R, q0, iters, w_rot):
        d, m = self.d, self.m
        d.qpos[self.qadr] = q0
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            ep = pos - d.site_xpos[self.site]
            Rc = d.xmat[self.body].reshape(3, 3)
            er = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1]) + np.cross(Rc[:, 2], R[:, 2]))
            if np.linalg.norm(ep) < 1e-3 and np.linalg.norm(er) < 0.01:
                break
            mujoco.mj_jacSite(m, d, jp, None, self.site)
            mujoco.mj_jacBody(m, d, None, jr, self.body)
            J = np.vstack([jp[:, self.vadr], w_rot * jr[:, self.vadr]])
            e = np.concatenate([ep, w_rot * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
            d.qpos[self.qadr] = np.clip(d.qpos[self.qadr] + np.clip(dq, -0.1, 0.1), self.lo, self.hi)
        mujoco.mj_kinematics(m, d)
        Rc = d.xmat[self.body].reshape(3, 3)
        ang = np.arccos(np.clip((np.trace(Rc.T @ R) - 1) / 2, -1, 1))
        return d.qpos[self.qadr].copy(), float(np.linalg.norm(pos - d.site_xpos[self.site])), float(ang)

    def solve(self, pos, R, q0, iters=300, w_rot=0.3, seeds=48, seed=0, tol=2e-3):
        """Start from q0 (smooth motion); if that ends in a poor local minimum, also try the zero pose, random
        starts near q0 and anywhere in the joint range. Among accurate solutions (< tol, < 3 deg) keep the one
        closest to q0, otherwise the most accurate. Returns (q, position error m)."""
        rng = np.random.default_rng(seed)
        q0 = np.asarray(q0, float)
        q, ep, ea = self._solve1(pos, R, q0, iters, w_rot)
        if ep < tol and ea < 0.05:
            return q, ep
        cands = [(q, ep, ea)]
        starts = [np.zeros_like(q0)]
        starts += [np.clip(q0 + rng.normal(0, 0.6, len(q0)), self.lo, self.hi) for _ in range(seeds // 2)]
        starts += [rng.uniform(np.maximum(self.lo, -2), np.minimum(self.hi, 2)) for _ in range(seeds // 2)]
        cands += [self._solve1(pos, R, s0, iters, w_rot) for s0 in starts]
        good = [c for c in cands if c[1] < tol and c[2] < 0.05]
        if good:
            q, ep, _ = min(good, key=lambda c: np.linalg.norm(c[0] - q0))
        else:
            q, ep, _ = min(cands, key=lambda c: c[1] + 0.05 * c[2])
        return q, ep


def rest_arms(model, data, right=True):
    """Put both arms (or only the left one) in ARM_REST, in qpos and as actuator targets."""
    for side, sign in (("left", 1), ("right", -1)) if right else (("left", 1),):
        for k, v in ARM_REST.items():
            v = sign * v if k == "shoulder_roll" else v
            data.qpos[model.joint(f"{side}_{k}_joint").qposadr[0]] = v
            data.ctrl[model.actuator(f"{side}_{k}").id] = v
    mujoco.mj_forward(model, data)


class WaypointScript:
    """run_viewer controller: right-arm joint targets interpolated between IK solutions of a waypoint list.
    waypoints: [(duration s, site pos (3,), hand R (3x3), hand closure 0..1 or (fingers, thumb), label)].
    The left arm rests; legs/waist hold their current targets."""

    def __init__(self, model, waypoints, site="r_grasp", verbose=True):
        self.m, self.ik = model, ArmIK(model, site=site)
        self.act = np.array([model.actuator(j.replace("_joint", "")).id for j in RIGHT_ARM])
        self.left = {model.actuator(f"left_{k}").id: v for k, v in ARM_REST.items()}
        q = np.array([ARM_REST[j.replace("right_", "").replace("_joint", "")] * (-1 if "roll" in j and "shoulder" in j else 1)
                      for j in RIGHT_ARM])
        self.q_prev, self.c_prev = q.copy(), np.zeros(2)
        self.plan, self.ik_err, self.targets = [], [], []
        for dur, pos, R, c, label in waypoints:
            q, err = self.ik.solve(np.asarray(pos, float), np.asarray(R, float), q)
            self.plan.append((dur, q.copy(), np.broadcast_to(np.asarray(c, float), 2).copy(), label))
            self.ik_err.append(err)
            self.targets.append(np.asarray(pos, float))
        self.ends = np.cumsum([p[0] for p in self.plan])
        self.verbose, self.seg, self.log = verbose, -1, []

    def __call__(self, model, data):
        k = int(np.searchsorted(self.ends, data.time, side="right"))
        for i, v in self.left.items():
            data.ctrl[i] = v
        if k >= len(self.plan):
            k = len(self.plan) - 1
            s = 1.0
        else:
            t0 = self.ends[k] - self.plan[k][0]
            s = np.clip((data.time - t0) / self.plan[k][0], 0, 1)
            s = s * s * (3 - 2 * s)                                   # smoothstep
        if k != self.seg:
            if self.seg >= 0:
                self.q_prev, self.c_prev = self.plan[self.seg][1], self.plan[self.seg][2]
            self.seg = k
            self.log.append((round(data.time, 2), self.plan[k][3]))
            if self.verbose:
                print(f"t={data.time:5.1f}s  {self.plan[k][3]}")
        dur, q, c, _ = self.plan[k]
        data.ctrl[self.act] = (1 - s) * self.q_prev + s * q
        set_hand(model, data, "R", (1 - s) * self.c_prev + s * c)


# ---------------------------------------------------------------------------------------------------------------
# Table, YCB objects and bowl
# ---------------------------------------------------------------------------------------------------------------
YCB_DIR = ROOT / "assets/ycb"
YCB_URL = "http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/google/{}_google_16k.tgz"
YCB_MASS = {"013_apple": 0.068, "017_orange": 0.047, "005_tomato_soup_can": 0.349, "024_bowl": 0.147}
TEX_DIR = ROOT / "assets/textures/door"


def ycb_files(name):
    """textured.obj + texture_map.png of a YCB object (google_16k), downloaded on first use (CC BY 4.0)."""
    d = YCB_DIR / name / "google_16k"
    if not (d / "textured.obj").exists():
        import tarfile
        import tempfile
        YCB_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            tgz = Path(tmp) / f"{name}.tgz"
            urllib.request.urlretrieve(YCB_URL.format(name), tgz)
            with tarfile.open(tgz) as tf:
                tf.extractall(YCB_DIR, filter="data")
    return d / "textured.obj", d / "texture_map.png"


def _obj_bounds(obj_path):
    v = np.array([ln.split()[1:4] for ln in open(obj_path) if ln.startswith("v ")], float)
    return v.min(0), v.max(0)


def add_table(spec, center, size, top_z, name="table"):
    """Wooden table: top centred at (center, top_z), size = (length x, width y), four legs."""
    if "tex_table_wood" not in [t.name for t in spec.textures]:
        spec.assets["table_wood.png"] = (TEX_DIR / "light-wood.png").read_bytes()
        spec.add_texture(name="tex_table_wood", type=mujoco.mjtTexture.mjTEXTURE_CUBE, file="table_wood.png")
        m = spec.add_material(name="table_wood", specular=0.3, shininess=0.2, texrepeat=[2, 2])
        m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tex_table_wood"
    hx, hy, th = size[0] / 2, size[1] / 2, 0.02
    b = spec.worldbody.add_body(name=name, pos=[center[0], center[1], top_z - th])
    b.add_geom(name=f"{name}_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, th], material="table_wood",
               friction=[1.0, 0.01, 0.001])
    leg_h = (top_z - 2 * th) / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.025, 0.025, leg_h], material="table_wood",
                       pos=[sx * (hx - 0.04), sy * (hy - 0.04), -th - leg_h])
    return b


def ycb_pose(name, xy, z, yaw=0.0):
    """Body pos and quat that put the mesh's bottom-centre at (xy, z), turned by yaw about the vertical."""
    lo, hi = _obj_bounds(ycb_files(name)[0])
    c = (lo + hi) / 2
    R = rot_z(yaw)
    off = R @ np.array([c[0], c[1], lo[2]])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return np.array([xy[0] - off[0], xy[1] - off[1], z - off[2]]), q


def add_ycb(spec, name, xy, z, yaw=0.0, free=True):
    """YCB object as a free body whose mesh bottom-centre sits at (xy, z). Collision = convex hull of the mesh."""
    obj, png = ycb_files(name)
    lo, hi = _obj_bounds(obj)
    c = (lo + hi) / 2
    spec.assets[f"{name}.obj"] = obj.read_bytes()
    spec.assets[f"{name}.png"] = png.read_bytes()
    spec.add_mesh(name=f"mesh_{name}", file=f"{name}.obj")
    spec.add_texture(name=f"tex_{name}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=f"{name}.png")
    mat = spec.add_material(name=f"mat_{name}", specular=0.2, shininess=0.3)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"tex_{name}"
    pos, q = ycb_pose(name, xy, z, yaw)
    b = spec.worldbody.add_body(name=name, pos=pos.tolist(), quat=q)
    if free:
        b.add_freejoint(name=f"{name}_free")
    if name == "024_bowl":
        b.add_geom(name=f"{name}_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"mesh_{name}",
                   material=f"mat_{name}", contype=0, conaffinity=0, group=1, mass=0)
        _bowl_collision(b, c, lo[2], YCB_MASS[name])
    else:
        b.add_geom(name=f"{name}_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"mesh_{name}",
                   material=f"mat_{name}", mass=YCB_MASS.get(name, 0.1), condim=4, friction=[1.2, 0.02, 0.002])
    return b


def _bowl_collision(body, c, z0, mass, n=16):
    """The bowl is concave, so its convex hull would be solid: build it from a disc and n sloped wall plates
    following the measured profile (bottom r 0.05 m at z 0.005, rim r 0.074 m at z 0.054)."""
    hide = dict(group=3, rgba=[0.8, 0.8, 0.8, 0.3], condim=4, friction=[1.0, 0.02, 0.002])
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.05, 0.0025, 0], pos=[c[0], c[1], z0 + 0.0025],
                  mass=mass * 0.3, **hide)
    r0, z_lo, r1, z_hi = 0.05, z0 + 0.004, 0.074, z0 + 0.054
    a = np.arctan2(r1 - r0, z_hi - z_lo)
    half_len = 0.5 * np.hypot(r1 - r0, z_hi - z_lo)
    rm, zm = (r0 + r1) / 2, (z_lo + z_hi) / 2
    for k in range(n):
        th = 2 * np.pi * k / n
        R = rot_z(th) @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R.flatten())
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.003, np.pi * rm / n + 0.002, half_len],
                      pos=[c[0] + rm * np.cos(th), c[1] + rm * np.sin(th), zm], quat=q, mass=mass * 0.7 / n, **hide)


# Pick-and-place scene: the robot (pelvis fixed at 0.793 m) faces a table at +x
PICK_TABLE = dict(center=(0.50, 0.0), size=(0.50, 0.90), top_z=0.78)
PICK_OBJECTS = {"013_apple": (0.34, -0.20), "005_tomato_soup_can": (0.58, -0.26),
                "017_orange": (0.47, 0.25), "024_bowl": (0.44, 0.0)}
PICK_TARGET = "013_apple"


def pick_scene_setup(spec):
    """extras hook: table with three YCB objects and a YCB bowl in front of the fixed-base G1."""
    add_hand_sites(spec)
    grasp_contacts(spec)
    t = PICK_TABLE
    add_table(spec, t["center"], t["size"], t["top_z"])
    for name, xy in PICK_OBJECTS.items():
        add_ycb(spec, name, xy, t["top_z"] + 0.001)


def bowl_center(model, data, bowl="024_bowl"):
    """World position of the bowl's rim centre at table height (accounts for the bowl's yaw)."""
    lo, hi = _obj_bounds(ycb_files(bowl)[0])
    c = (lo + hi) / 2
    return data.body(bowl).xpos + data.body(bowl).xmat.reshape(3, 3) @ [c[0], c[1], 0.0]


def pick_place_waypoints(model, data, target=PICK_TARGET, bowl="024_bowl"):
    """Waypoints (r_grasp site = object centre when grasped): raise the hand, come down on the object from above
    with the palm down, close, lift, carry over the bowl, lower, open, retract."""
    mujoco.mj_forward(model, data)
    c = data.geom_xpos[model.geom(f"{target}_geom").id].copy()     # mesh geom frame = object centre of mass
    top = PICK_TABLE["top_z"]
    bc = bowl_center(model, data, bowl)
    R, R0 = R_TOP_GRASP, R_HANDSHAKE
    raised = np.array([0.12, -0.26, top + 0.20])          # hand up beside the body, clear of the table edge
    over_bowl = np.array([bc[0], bc[1], top + 0.17])
    return [(1.2, raised, R0, 0.0, "raise hand"),
            (1.5, c + [0, 0, 0.12], R, 0.0, "above the object, palm down"),
            (1.2, c, R, 0.0, "lower onto the object"),
            (1.0, c, R, 0.9, "close hand"),
            (1.2, c + [0, 0, 0.14], R, 0.9, "lift"),
            (1.8, over_bowl, R, 0.9, "carry over the bowl"),
            (0.8, over_bowl - [0, 0, 0.05], R, 0.9, "lower into the bowl"),
            (0.8, over_bowl - [0, 0, 0.05], R, 0.0, "open hand"),
            (1.0, over_bowl + [0, 0, 0.06], R, 0.0, "lift the hand"),
            (1.5, raised, R0, 0.0, "back beside the body")]


def object_in_bowl(model, data, target=PICK_TARGET, bowl="024_bowl"):
    p = data.geom_xpos[model.geom(f"{target}_geom").id]
    bc = bowl_center(model, data, bowl)
    return bool(np.hypot(*(p[:2] - bc[:2])) < 0.07 and p[2] < PICK_TABLE["top_z"] + 0.09), p


# ---------------------------------------------------------------------------------------------------------------
# robosuite door_lock.xml on a table
# ---------------------------------------------------------------------------------------------------------------
DOOR_TABLE = dict(center=(0.55, -0.22), size=(0.40, 0.90), top_z=0.68)
DOOR_POS = (0.52, -0.20)       # door_lock root (frame posts stand on the table top)
_ATTACHED = []


def _robosuite_assets():
    import importlib.util
    return Path(importlib.util.find_spec("robosuite").submodule_search_locations[0]) / "models/assets"


def add_door_lock(spec, xy=DOOR_POS, top_z=DOOR_TABLE["top_z"], prefix="dl_"):
    """Attach robosuite's door_lock.xml (latched door with a lever handle). Texture files are passed through
    spec.assets (the URDF parent strips directories from file paths)."""
    rs = _robosuite_assets()
    xml = (rs / "objects/door_lock.xml").read_text()
    for tex in ("light-wood", "dark-wood", "brass-ambra"):
        xml = xml.replace(f"../textures/{tex}.png", f"rs_{tex}.png")
        spec.assets[f"rs_{tex}.png"] = (rs / f"textures/{tex}.png").read_bytes()
    child = mujoco.MjSpec.from_string(xml, assets={k: v for k, v in spec.assets.items() if k.startswith("rs_")})
    child.compiler.degree = False
    frame = spec.worldbody.add_frame(pos=[xy[0], xy[1], top_z + 0.3])
    spec.attach(child, frame=frame, prefix=prefix)
    _ATTACHED.append(child)        # the parent refers to the child spec until it is compiled: keep it alive


def door_scene_setup(spec):
    """extras hook: table + robosuite door_lock in front of the fixed-base G1."""
    add_hand_sites(spec)
    grasp_contacts(spec)
    t = DOOR_TABLE
    add_table(spec, t["center"], t["size"], t["top_z"])
    add_door_lock(spec)


DOOR_UNLOCK = 1.45     # latch angle (rad) at which the latch tip clears the frame post (measured: 1.2 still locked)
DOOR_OPEN = 0.30       # hinge angle the robot pulls the door to (joint limit 0.4)


def door_waypoints(model, data, grip_dy=-0.045, turn=DOOR_UNLOCK, open_=DOOR_OPEN, prefix="dl_", hook=0.45):
    """Grip the lever from above, turn it down about the latch axis until the latch clears, pull the door open
    about the hinge, push it closed, turn the lever back, let go.
    The lever is only ~6.5 cm in front of the door, so the fingers are pre-curled (`hook`) before the hand comes
    down: the finger roots sit just past the bar and the curled fingers drop into the gap behind it."""
    mujoco.mj_forward(model, data)
    lj, hj = model.joint(prefix + "latch_joint").id, model.joint(prefix + "hinge").id
    piv, ax = data.xanchor[lj].copy(), data.xaxis[lj].copy()
    hinge, hax = data.xanchor[hj].copy(), data.xaxis[hj].copy()
    bar = data.geom(prefix + "handle").xpos.copy()
    c0 = bar + [0, grip_dy, 0]           # bar point under the palm centre, towards the free end of the lever
    Rg = rot_x(-np.pi / 2) @ R_HANDSHAKE                        # palm down, fingers towards the door
    L = np.array([-0.045, -0.11, 0.0])                          # bar centre in the hand frame
    site = lambda c, R: c + R @ (np.array(GRASP_SITE) - L)

    def axis_rot(a, th):
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, a, th)
        M = np.zeros(9)
        mujoco.mju_quat2Mat(M, q)
        return M.reshape(3, 3)

    def pose(th, ph):
        """grip point and hand R with the lever turned by th and the door opened by ph."""
        Rl, Rh = axis_rot(ax, th), axis_rot(hax, ph)
        c = piv + Rl @ (c0 - piv)
        c = hinge + Rh @ (c - hinge)
        R = Rh @ Rl @ Rg
        return site(c, R), R

    top = DOOR_TABLE["top_z"]
    raised = np.array([0.12, -0.26, top + 0.40])
    p0, R0 = pose(0, 0)
    high = p0 + [0, 0, 0.14]          # straight above: the hand comes down vertically, so the hooked fingers drop
                                      # behind the bar and the thumb in front of it
    front = high - [0.12, 0, 0]       # in front of the lever (robot side), at the same height
    wps = [(1.2, raised, R_HANDSHAKE, 0.0, "raise hand"),
           (1.2, front, R0, hook, "hand forward, palm down, fingers hooked"),
           (0.8, high, R0, hook, "over the lever"),
           (1.0, p0 + [0, 0, 0.06], R0, hook, "above the lever"),
           (1.0, p0, R0, hook, "lower onto the lever"),
           (0.8, p0, R0, 0.9, "grip the lever")]
    for k, f in enumerate((0.33, 0.66, 1.0)):
        wps.append((0.8, *pose(f * turn, 0), 0.9, "turn the lever down" if k == 0 else "..."))
    for k, f in enumerate((0.33, 0.66, 1.0)):
        wps.append((0.8, *pose(turn, f * open_), 0.9, "pull the door open" if k == 0 else "..."))
    wps.append((1.0, *pose(turn, open_), 0.9, "hold open"))
    for k, f in enumerate((0.5, 0.0)):
        wps.append((0.9, *pose(turn, f * open_), 0.9, "push the door closed" if k == 0 else "..."))
    for k, f in enumerate((0.5, 0.0)):
        wps.append((0.8, *pose(f * turn, 0), 0.9, "turn the lever back (latch)" if k == 0 else "..."))
    wps += [(0.8, p0, R0, 0.25, "let go"),
            (0.8, p0 + [-0.07, 0, 0.01], R0, 0.25, "pull the hand back (fingers clear the lever)"),
            (1.0, front + [0, 0, 0.02], R0, 0.0, "hand up and back"),
            (1.5, raised, R_HANDSHAKE, 0.0, "back beside the body")]
    return wps


# ---------------------------------------------------------------------------------------------------------------
# Small helpers for the notebook cells
# ---------------------------------------------------------------------------------------------------------------
class Chain:
    """Call several run_viewer controllers in order."""

    def __init__(self, *fns):
        self.fns = fns

    def __call__(self, model, data):
        for f in self.fns:
            f(model, data)


class JointMonitor:
    """run_viewer controller that records the min/max of some joints (e.g. how far the lever turned)."""

    def __init__(self, model, joints):
        self.adr = {j: model.joint(j).qposadr[0] for j in joints}
        self.lo = {j: np.inf for j in joints}
        self.hi = {j: -np.inf for j in joints}

    def __call__(self, model, data):
        for j, a in self.adr.items():
            self.lo[j], self.hi[j] = min(self.lo[j], data.qpos[a]), max(self.hi[j], data.qpos[a])

    def summary(self):
        return {j: (round(float(self.lo[j]), 3), round(float(self.hi[j]), 3)) for j in self.adr}


def settle(model, data, seconds=0.3):
    """Rest the arms and let the objects settle on the table before a script reads their positions."""
    rest_arms(model, data)
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    data.time = 0.0


# ---------------------------------------------------------------------------------------------------------------
# Demonstration data for fine-tuning: randomized pick-and-place episodes recorded at the control rate
# ---------------------------------------------------------------------------------------------------------------
# Target fruit -> instruction. Only the apple for now: the lighter, smaller orange slips out of this grasp
# (5 of 8 dropped in a test) and stays on the table as a distractor.
PICK_TASKS = {"013_apple": "pick up the apple and place it in the bowl"}
# Sampling regions (x range, y range) for the bottom-centre of each object on the table
PICK_REGIONS = {"target": ((0.30, 0.37), (-0.24, -0.14)),
                "024_bowl": ((0.40, 0.48), (-0.05, 0.07)),
                "other_fruit": ((0.44, 0.60), (0.14, 0.32)),
                "005_tomato_soup_can": ((0.54, 0.62), (-0.34, -0.16))}
# Recorded joints (the dataset's state and action vectors, in this order): 29 values
HAND_JOINTS = ["index_proximal", "middle_proximal", "ring_proximal", "pinky_proximal",
               "thumb_proximal_yaw", "thumb_proximal_pitch"]
G1_LAYOUT = {
    "left_arm": [f"left_{j}" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                       "wrist_roll", "wrist_pitch", "wrist_yaw")],
    "right_arm": [f"right_{j}" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                         "wrist_roll", "wrist_pitch", "wrist_yaw")],
    "waist": ["waist_yaw", "waist_roll", "waist_pitch"],
    "left_hand": [f"L_{j}" for j in HAND_JOINTS],
    "right_hand": [f"R_{j}" for j in HAND_JOINTS],
}


def layout_names():
    return [n for names in G1_LAYOUT.values() for n in names]


class G1Recorder:
    """Reads the 29 recorded joints: state = joint positions, action = actuator targets (ctrl)."""

    def __init__(self, model):
        names = layout_names()
        self.qadr = np.array([model.joint(n + "_joint").qposadr[0] for n in names])
        self.act = np.array([model.actuator(n).id for n in names])

    def state(self, data):
        return data.qpos[self.qadr].astype(np.float32)

    def action(self, data):
        return data.ctrl[self.act].astype(np.float32)


def _place(model, data, name, xy, yaw):
    pos, q = ycb_pose(name, xy, PICK_TABLE["top_z"] + 0.001, yaw)
    adr = model.joint(f"{name}_free").qposadr[0]
    data.qpos[adr:adr + 3], data.qpos[adr + 3:adr + 7] = pos, q
    data.qvel[model.joint(f"{name}_free").dofadr[0]:][:6] = 0


def randomize_pick(model, data, rng, target=None, min_gap=0.13):
    """Reset, choose the target fruit (from PICK_TASKS), sample object poses in PICK_REGIONS (rejecting overlaps),
    settle the objects with the arms at rest. Returns the target name."""
    target = target or str(rng.choice(list(PICK_TASKS)))
    other = "017_orange" if target == "013_apple" else "013_apple"
    regions = {target: PICK_REGIONS["target"], "024_bowl": PICK_REGIONS["024_bowl"],
               other: PICK_REGIONS["other_fruit"], "005_tomato_soup_can": PICK_REGIONS["005_tomato_soup_can"]}
    for _ in range(100):
        xy = {n: np.array([rng.uniform(*rx), rng.uniform(*ry)]) for n, (rx, ry) in regions.items()}
        names = list(xy)
        if all(np.linalg.norm(xy[a] - xy[b]) > min_gap for i, a in enumerate(names) for b in names[i + 1:]):
            break
    mujoco.mj_resetData(model, data)
    for n in names:
        _place(model, data, n, xy[n], rng.uniform(0, 2 * np.pi))
    settle(model, data)
    return target


def record_pick_episode(model, data, renderer, rng, fps=20, camera="policy_cam", time_jitter=0.15, tail=0.6):
    """One randomized scripted pick-and-place episode, recorded at `fps` (the controller also runs at `fps`).
    Returns dict(task, target, frames (T,H,W,3) uint8, state (T,29), action (T,29), success)."""
    target = randomize_pick(model, data, rng)
    wps = pick_place_waypoints(model, data, target=target)
    wps = [(w[0] * rng.uniform(1 - time_jitter, 1 + time_jitter),) + tuple(w[1:]) for w in wps]
    script = WaypointScript(model, wps, verbose=False)
    rec = G1Recorder(model)
    n_sub = int(round(1.0 / fps / model.opt.timestep))
    frames, states, actions = [], [], []
    while data.time < script.ends[-1] + tail:
        renderer.update_scene(data, camera)
        frames.append(renderer.render().copy())
        states.append(rec.state(data))
        script(model, data)
        actions.append(rec.action(data))
        for _ in range(n_sub):
            mujoco.mj_step(model, data)
    ok, _ = object_in_bowl(model, data, target=target)
    return dict(task=PICK_TASKS[target], target=target, frames=np.stack(frames), state=np.stack(states),
                action=np.stack(actions), success=ok, ik_err=max(script.ik_err))


# ---------------------------------------------------------------------------------------------------------------
# Running a GR00T policy fine-tuned on that data (same joints, camera and rate as the recording)
# ---------------------------------------------------------------------------------------------------------------
class GrootJointRunner:
    """run_viewer controller for a GR00T checkpoint fine-tuned on G1_LAYOUT data (third_party/g1_inspire_config.py).
    client: anything with act(frames (T,H,W,3), {group: (D,)}, task) -> ({group: (horizon, D)}, ms).
    Every `exec_horizon` control steps it renders policy_cam, queries the policy and then plays the chunk."""

    def __init__(self, client, model, task, control_dt=0.05, exec_horizon=8, image_hw=(360, 640),
                 camera="policy_cam"):
        self.client, self.task, self.dt, self.h, self.camera = client, task, control_dt, exec_horizon, camera
        self.rec = G1Recorder(model)
        self.lo, self.hi = model.actuator_ctrlrange[self.rec.act].T
        self.slices, k = {}, 0
        for g, names in G1_LAYOUT.items():
            self.slices[g] = slice(k, k + len(names))
            k += len(names)
        self.renderer = mujoco.Renderer(model, *image_hw)
        self.next_t, self.chunk, self.k, self.latency_ms = 0.0, None, 0, []

    def __call__(self, model, data):
        if data.time + 1e-9 < self.next_t:
            return
        self.next_t = data.time + self.dt
        if self.chunk is None or self.k >= self.h:
            self.renderer.update_scene(data, self.camera)
            frame = self.renderer.render()
            st = self.rec.state(data)
            self.chunk, ms = self.client.act(frame[None], {g: st[s] for g, s in self.slices.items()}, self.task)
            self.k = 0
            self.latency_ms.append(ms)
        a = np.concatenate([self.chunk[g][min(self.k, len(self.chunk[g]) - 1)] for g in G1_LAYOUT])
        data.ctrl[self.rec.act] = np.clip(a, self.lo, self.hi)
        self.k += 1

    def close(self):
        self.renderer.close()


JointPolicyRunner = GrootJointRunner          # the runner is not GR00T-specific: any client with act()


class FlatPolicy:
    """Adapter for a policy server that takes one concatenated state vector and returns one action array
    (pi0.5, third_party/pi05_server.py): gives it the act() interface GrootJointRunner expects.
    client: policy_client.PolicyClient."""

    def __init__(self, client, video_key="ego_view", state_key="state", action_key="actions"):
        self.client, self.video_key, self.state_key, self.action_key = client, video_key, state_key, action_key

    def act(self, frames, state, task):
        vec = np.concatenate([np.asarray(state[g], np.float32).ravel() for g in G1_LAYOUT])
        out, ms = self.client.get_action({self.video_key: frames}, {self.state_key: vec}, task)
        a, chunk, k = out[self.action_key], {}, 0
        for g, names in G1_LAYOUT.items():
            chunk[g] = a[:, k:k + len(names)]
            k += len(names)
        return chunk, ms


def eval_pick_policy(model, data, make_runner, n=20, seconds=16.0, seed=1000, verbose=True):
    """Closed-loop success rate on n randomized scenes (same distribution as the dataset, other seeds).
    make_runner(model) -> controller with .close(); the scene is stepped like run_viewer (20 ms frames)."""
    rng = np.random.default_rng(seed)
    results = []
    for i in range(n):
        target = randomize_pick(model, data, rng)
        runner = make_runner(model)
        try:
            while data.time < seconds:
                runner(model, data)
                for _ in range(10):
                    mujoco.mj_step(model, data)
        finally:
            runner.close()
        ok, p = object_in_bowl(model, data, target=target)
        lifted = data.geom_xpos[model.geom(f"{target}_geom").id][2] > PICK_TABLE["top_z"] + 0.06
        results.append(ok)
        if verbose:
            print(f"  scene {i:2d}: {'in the bowl' if ok else ('held up' if lifted else 'not in the bowl')}"
                  f" | apple at {np.round(p, 2)}")
    return float(np.mean(results)), results
