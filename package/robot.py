"""RB-Y1 smart-lab environment: simulation, sensors (RGB-D, LiDAR, IMU, encoders, F/T) and base control.

Ground-truth (GT) accessors are explicitly named gt_* and are used only for dataset generation,
evaluation and the documented Known-pose Mapping simplification.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path


def ensure_display():
    """MuJoCo renders off-screen through GLFW, which needs an X display. Kernels started by VS Code (or SSH
    shells) often have no DISPLAY: fall back to the running local X server (e.g. :1)."""
    if os.environ.get("DISPLAY") or os.environ.get("MUJOCO_GL") in ("egl", "osmesa"):
        return os.environ.get("DISPLAY")
    xs = sorted(Path("/tmp/.X11-unix").glob("X*"))
    if xs:
        os.environ["DISPLAY"] = ":" + xs[0].name[1:]
    return os.environ.get("DISPLAY")


ensure_display()
import mujoco  # noqa: E402
import numpy as np

import scene

WHEEL_R = 0.1           # m (measured 0.099 in sim)
TRACK = 0.53            # m (wheel y offsets +-0.265)
AXLE_X = 0.228          # m, wheel axle is ahead of the base origin
ARM_HOME = {  # compact carry pose: elbows fully bent, grippers up beside the shoulders (rad)
    "right_arm_2_act": -0.05, "right_arm_4_act": -2.5, "left_arm_2_act": 0.05, "left_arm_4_act": -2.5,
}
TORSO_HOME = {"link2_act": 0.0, "link3_act": 0.0, "link4_act": 0.0}
HEAD_TILT_DEFAULT = 0.35


class SmartLab:
    def __init__(self, lighting: float = 1.0, rebuild: bool = True, width: int = 640, height: int = 480):
        path = scene.build(lighting) if rebuild else scene.ENV_DIR / "smart_lab.xml"
        self.meta = json.loads((scene.ENV_DIR / "objects.json").read_text())
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self.W, self.H = width, height
        self._renderers: dict[tuple, mujoco.Renderer] = {}
        # live viewer state (see open_viewer)
        self.viewer = None
        self.viewer_path = None        # planned path (N,2) drawn in green
        self.viewer_goal = None        # goal (x, y) drawn in magenta
        self.viewer_caption = ""       # task state text (ASCII: MuJoCo's viewer font has no Hangul)
        self.viewer_nav = None         # Navigator whose pose estimate is drawn (blue arrow)
        m = self.model
        self.act = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
        self.base_body = m.body("base").id
        self.lidar_site = m.site("lidar").id
        self.light_ids = [i for i in range(m.nlight)
                          if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_LIGHT, i) or "").startswith("light_")]
        self.light_base = m.light_diffuse.copy()
        self.headlight_base = (m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy())
        self._build_object_index()
        self.odom = np.zeros(3)
        self._wheel_prev = None
        self.v_cmd = np.zeros(2)
        self.reset()

    # ------------------------------------------------------------------ setup
    def _build_object_index(self):
        """Map every geom to a semantic object instance (for GT segmentation)."""
        m = self.model
        self.objects = {o["name"]: o for o in self.meta["objects"]}
        self.obj_names = list(self.objects)
        self.obj_id = {n: i + 1 for i, n in enumerate(self.obj_names)}  # 0 = background
        body_to_obj = {}
        for n in self.obj_names:
            try:
                body_to_obj[m.body(n).id] = self.obj_id[n]
            except KeyError:
                pass
        self.geom_obj = np.zeros(m.ngeom, dtype=np.int32)
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            while b != 0 and b not in body_to_obj:
                b = m.body_parentid[b]
            self.geom_obj[g] = body_to_obj.get(b, 0)
        # robot geoms -> -1 so they can be ignored
        robot_bodies = set()
        for b in range(m.nbody):
            r = b
            while r != 0 and r != self.base_body:
                r = m.body_parentid[r]
            if r == self.base_body:
                robot_bodies.add(b)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in robot_bodies:
                self.geom_obj[g] = -1

    def reset(self, pose=None, head_tilt=HEAD_TILT_DEFAULT, settle=300):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        if pose is not None:
            self.set_base_pose(*pose)
        for k, v in {**ARM_HOME, **TORSO_HOME}.items():
            jid = m.actuator_trnid[self.act[k], 0]
            d.qpos[m.jnt_qposadr[jid]] = v
            d.ctrl[self.act[k]] = v
        self.set_head(0.0, head_tilt, wait=False)
        d.ctrl[self.act["right_finger_act"]] = 0.0
        d.ctrl[self.act["left_finger_act"]] = 0.0
        mujoco.mj_forward(m, d)
        self._wheel_prev = self._wheels()
        self.step(settle)
        self.odom = np.array(self.drive_pose())   # wheel odometry of the axle midpoint, initialised at the known start pose
        self._wheel_prev = self._wheels()
        self.v_cmd[:] = 0

    def set_base_pose(self, x, y, yaw):
        """Teleport the base (used only for dataset generation / resets, never during a task)."""
        m, d = self.model, self.data
        adr = m.jnt_qposadr[m.joint("world_j").id]
        d.qpos[adr:adr + 3] = [x, y, 0.0]
        d.qpos[adr + 3:adr + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        d.qvel[m.jnt_dofadr[m.joint("world_j").id]:][:6] = 0
        mujoco.mj_forward(m, d)
        self.odom = np.array(self.drive_pose())
        self._wheel_prev = self._wheels()

    # ------------------------------------------------------------------ stepping
    def step(self, n=1, callback=None, every=0):
        for i in range(n):
            mujoco.mj_step(self.model, self.data)
            self._update_odom()
            if self.viewer is not None and self._v_count % 5 == 0:
                self._viewer_tick()
            self._v_count += 1
            if callback is not None and every and i % every == 0:
                callback(self)

    # ------------------------------------------------------------------ live viewer
    _v_count = 0

    def open_viewer(self, speed=1.0, follow=True, camera_inset=True, distance=6.0, elevation=-68):
        """Open MuJoCo's interactive viewer window; afterwards every simulation step is shown live.
        speed: playback rate relative to real time (1.0 = real time, 2.0 = twice as fast)."""
        import mujoco.viewer
        if self.viewer is not None and self.viewer.is_running():
            self.viewer_speed = speed
            return self.viewer
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data, show_left_ui=False, show_right_ui=False)
        self.viewer_speed, self._v_inset = speed, camera_inset
        self._v_sim_ref, self._v_wall_ref = self.data.time, time.perf_counter()
        self._v_last_sync = self._v_last_img = 0.0
        if follow:
            with self.viewer.lock():
                c = self.viewer.cam
                c.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                c.trackbodyid = self.base_body
                c.distance, c.elevation, c.azimuth = distance, elevation, 200
        self.viewer.sync()
        return self.viewer

    def close_viewer(self):
        if self.viewer is not None:
            try:
                self.viewer.close()
            except Exception:
                pass
        self.viewer = None

    def _viewer_tick(self):
        v = self.viewer
        if not v.is_running():
            self.viewer = None
            return
        now = time.perf_counter()
        t = self.data.time
        if t < self._v_sim_ref:                      # mj_resetData / reset() restarted the clock
            self._v_sim_ref, self._v_wall_ref = t, now
        lag = (t - self._v_sim_ref) / self.viewer_speed - (now - self._v_wall_ref)
        if lag > 0.002:
            time.sleep(lag)                          # pace the simulation to the requested speed
            now = time.perf_counter()
        elif lag < -0.5:                             # heavy computation (perception) -> re-anchor, no catch-up
            self._v_sim_ref, self._v_wall_ref = t, now
        if now - self._v_last_sync >= 1 / 30:
            self._viewer_overlay(now)
            v.sync()
            self._v_last_sync = now

    def _viewer_overlay(self, now):
        v = self.viewer
        with v.lock():
            scn = v.user_scn
            scn.ngeom = 0

            def add(gtype, size, pos, rgba, frm=None, to=None, width=0.02):
                if scn.ngeom >= scn.maxgeom:
                    return
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float), np.eye(3).ravel(),
                                    np.asarray(rgba, np.float32))
                if frm is not None:
                    mujoco.mjv_connector(g, gtype, width, np.asarray(frm, float), np.asarray(to, float))
                scn.ngeom += 1
            if self.viewer_path is not None and len(self.viewer_path) > 1:
                for a, b in zip(self.viewer_path[:-1], self.viewer_path[1:]):
                    add(mujoco.mjtGeom.mjGEOM_CAPSULE, [0.02, 0, 0], [0, 0, 0], [0.1, 0.85, 0.2, 0.9],
                        [a[0], a[1], 0.03], [b[0], b[1], 0.03])
            if self.viewer_goal is not None:
                gx, gy = self.viewer_goal[:2]
                add(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.18, 0.01, 0], [gx, gy, 0.01], [0.95, 0.2, 0.75, 0.7])
            nav = self.viewer_nav
            if nav is not None and getattr(nav, "slam", None) is not None:
                x, y, th = nav.slam.pose
                add(mujoco.mjtGeom.mjGEOM_ARROW, [0, 0, 0], [0, 0, 0], [0.15, 0.45, 1.0, 0.9],
                    [x, y, 1.9], [x + 0.5 * math.cos(th), y + 0.5 * math.sin(th), 1.9], width=0.04)
            x, y, _ = self.gt_pose()
            room = next((r for r, (x0, y0, x1, y1) in scene.ROOMS.items() if x0 <= x <= x1 and y0 <= y <= y1), "-")
            txt = f"t = {self.data.time:6.1f} s   x{self.viewer_speed:g}   room: {room}"
            if nav is not None and getattr(nav, "slam", None) is not None:
                err = math.hypot(nav.slam.pose[0] - x, nav.slam.pose[1] - y)
                txt += f"   SLAM err {100 * err:.1f} cm"
        v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                      "RB-Y1 smart lab", (self.viewer_caption or "-") + "\n" + txt)])
        if self._v_inset and now - self._v_last_img > 0.1:
            img = np.ascontiguousarray(self.render("head_rgbd", 320, 240))   # set_images handles the GL row order
            vp = v.viewport
            if vp is not None and vp.width > 400:
                v.set_images([(mujoco.MjrRect(vp.width - 330, 10, 320, 240), img)])
            self._v_last_img = now

    def _wheels(self):
        d = self.data
        return np.array([d.joint("left_wheel").qpos[0], d.joint("right_wheel").qpos[0]])

    def _update_odom(self):
        w = self._wheels()
        dl, dr = (w - self._wheel_prev) * WHEEL_R
        self._wheel_prev = w
        ds, dth = (dl + dr) / 2, (dr - dl) / TRACK
        th = self.odom[2] + dth / 2
        self.odom += [ds * math.cos(th), ds * math.sin(th), dth]

    # ------------------------------------------------------------------ actuation
    def drive(self, v: float, w: float, accel=0.8, alpha=1.5, dt=None):
        """Differential-drive command (m/s, rad/s) with acceleration limits; dt = control period."""
        dt = dt or self.model.opt.timestep
        tgt = np.array([v, w])
        lim = np.array([accel, alpha]) * dt
        self.v_cmd += np.clip(tgt - self.v_cmd, -lim, lim)
        vv, ww = self.v_cmd
        d = self.data
        d.ctrl[self.act["left_wheel_act"]] = (vv - ww * TRACK / 2) / WHEEL_R
        d.ctrl[self.act["right_wheel_act"]] = (vv + ww * TRACK / 2) / WHEEL_R

    def stop(self, steps=400):
        for _ in range(steps):
            self.drive(0, 0, accel=1.5, alpha=3)
            self.step()

    def set_head(self, pan, tilt, wait=True):
        self.data.ctrl[self.act["head_0_act"]] = pan
        self.data.ctrl[self.act["head_1_act"]] = tilt
        if wait:
            self.step(300)

    def set_door(self, name: str, open_: bool, wait=True):
        """Scripted automatic-door opener (NOT a robot manipulation)."""
        sign = scene.DOORS[name]["sign"]
        self.data.ctrl[self.act[f"{name}_opener"]] = sign * 1.5 if open_ else 0.0
        if wait:
            self.step(1500)

    def door_angle(self, name):
        return float(self.data.joint(f"{name}_hinge").qpos[0])

    def set_lighting(self, scale: float, ambient: bool = True):
        """Scale ceiling lights; with ambient=True the global (head)light is scaled as well."""
        self.model.light_diffuse[self.light_ids] = self.light_base[self.light_ids] * scale
        amb, dif = self.headlight_base
        k = scale if ambient else 1.0
        self.model.vis.headlight.ambient[:] = amb * min(k, 1.0)
        self.model.vis.headlight.diffuse[:] = dif * min(k, 1.0)

    # ------------------------------------------------------------------ GT (eval / known-pose only)
    def gt_pose(self):
        d = self.data
        R = d.body("base").xmat.reshape(3, 3)
        x, y = d.body("base").xpos[:2]
        return float(x), float(y), float(math.atan2(R[1, 0], R[0, 0]))

    def drive_pose(self):
        """Pose of the wheel-axle midpoint (the point that does not move when rotating in place)."""
        x, y, yaw = self.gt_pose()
        return x + AXLE_X * math.cos(yaw), y + AXLE_X * math.sin(yaw), yaw

    def gt_object_pos(self, name):
        return self.data.body(name).xpos.copy()

    # ------------------------------------------------------------------ sensors
    def renderer(self, w, h):
        key = (w, h)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, h, w)
        return self._renderers[key]

    def seg_renderer(self, w, h):
        """Separate renderer without multisample anti-aliasing: MSAA blends the colour-encoded ids at edges."""
        key = ("seg", w, h)
        if key not in self._renderers:
            q = self.model.vis.quality.offsamples
            self.model.vis.quality.offsamples = 0
            try:
                self._renderers[key] = mujoco.Renderer(self.model, h, w)
            finally:
                self.model.vis.quality.offsamples = q
        return self._renderers[key]

    def camera_intrinsics(self, cam: str, w=None, h=None):
        w, h = w or self.W, h or self.H
        fovy = self.model.cam_fovy[self.model.camera(cam).id]
        f = 0.5 * h / math.tan(math.radians(fovy) / 2)
        return np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])

    def camera_pose(self, cam: str):
        """Return (position, rotation) of the camera in world frame (OpenCV convention: x right, y down, z forward)."""
        c = self.data.cam(cam)
        R_mj = c.xmat.reshape(3, 3)  # columns: x right, y up, -z forward
        R_cv = R_mj @ np.diag([1, -1, -1])
        return c.xpos.copy(), R_cv

    def rgbd(self, cam="head_rgbd", w=None, h=None, seg=False):
        """RGB (uint8), depth (m, float32) and optionally GT instance mask (int, 0=bg, -1=robot)."""
        w, h = w or self.W, h or self.H
        r = self.renderer(w, h)
        r.update_scene(self.data, cam)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(self.data, cam)
        depth = r.render().copy()
        r.disable_depth_rendering()
        out = {"rgb": rgb, "depth": depth}
        if seg:
            # Alpha blending corrupts the colour-encoded segmentation ids: render building glass (door windows,
            # fume-hood sash) invisible and everything else opaque, then restore the materials.
            m = self.model
            mat_a, geom_a = m.mat_rgba[:, 3].copy(), m.geom_rgba[:, 3].copy()
            m.mat_rgba[:, 3] = 1.0
            m.geom_rgba[:, 3] = 1.0
            m.mat_rgba[m.material("glass").id, 3] = 0.0
            rs = self.seg_renderer(w, h)
            try:
                rs.enable_segmentation_rendering()
                rs.update_scene(self.data, cam)
                s = rs.render()
            finally:
                rs.disable_segmentation_rendering()
                m.mat_rgba[:, 3], m.geom_rgba[:, 3] = mat_a, geom_a
            gid, typ = s[..., 0], s[..., 1]
            inst = np.zeros(gid.shape, np.int32)
            valid = (typ == int(mujoco.mjtObj.mjOBJ_GEOM)) & (gid >= 0)
            inst[valid] = self.geom_obj[gid[valid]]
            out["inst"] = inst
        return out

    def render(self, cam, w=1280, h=720):
        r = self.renderer(w, h)
        r.update_scene(self.data, cam)
        return r.render().copy()

    def render_track(self, w=960, h=540, distance=4.0, azimuth=None, elevation=-45.0, lookat=None):
        """Third-person view from a free camera that follows the robot (videos / figures)."""
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        x, y, yaw = self.gt_pose()
        cam.lookat[:] = lookat if lookat is not None else (x, y, 0.7)
        cam.distance = distance
        cam.azimuth = math.degrees(yaw) + 180 + 25 if azimuth is None else azimuth
        cam.elevation = elevation
        r = self.renderer(w, h)
        r.update_scene(self.data, cam)
        return r.render().copy()

    def lidar(self, n=360, max_range=12.0):
        """360-degree 2D LiDAR from the base (environment geoms only: groups 0 and 4)."""
        m, d = self.model, self.data
        pnt = d.site_xpos[self.lidar_site].copy()
        _, _, yaw = self.gt_pose()
        ang = np.linspace(-math.pi, math.pi, n, endpoint=False)
        vec = np.stack([np.cos(ang + yaw), np.sin(ang + yaw), np.zeros(n)], 1).ravel()
        geomid = np.zeros(n, np.int32)
        dist = np.zeros(n)
        group = np.array([1, 0, 0, 0, 1, 0], np.uint8)
        mujoco.mj_multiRay(m, d, pnt, vec, group, 1, self.base_body, geomid, dist, None, n, max_range)
        dist[(geomid < 0) | (dist < 0)] = np.inf
        return ang, dist  # angles in the robot frame

    def imu(self):
        d = self.data
        return {"acc": d.sensor("imu_acc").data.copy(), "gyro": d.sensor("imu_gyro").data.copy()}

    def wrist_ft(self, side="r"):
        d = self.data
        return np.concatenate([d.sensor(f"ft_{side}_force").data, d.sensor(f"ft_{side}_torque").data])

    def joint_state(self):
        m, d = self.model, self.data
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
        return {n: float(d.joint(n).qpos[0]) for n in names if n and not n.endswith(("_free", "_hinge"))}


def backproject(depth, K, pos, R, mask=None, stride=1):
    """Depth image -> world points (OpenCV camera convention)."""
    h, w = depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride]
    keep = (z > 0.05) & (z < 15)
    if mask is not None:
        keep &= mask[::stride, ::stride]
    u, v, z = u[keep], v[keep], z[keep]
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    pc = np.stack([x, y, z], 1)
    return pc @ R.T + pos
