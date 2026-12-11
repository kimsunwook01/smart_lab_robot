"""Mapping, spatial/object memory, path planning and base control.

* Mapping is **Known-pose Mapping**: LiDAR scans are integrated into a log-odds occupancy grid at the
  simulator's robot pose (no SLAM). Wheel odometry is logged in parallel to quantify its drift.
* Planning: A* on the occupancy grid inflated by the robot radius, with a clearance cost.
* Control: pure-pursuit differential-drive tracking with rotate-in-place.
* Doors: a closed door is detected from LiDAR; the scripted door opener is triggered (NOT robot
  manipulation) and the opening is verified with LiDAR before re-planning.
"""
from __future__ import annotations

import heapq
import math
import re
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

import scene

RES = 0.05
ORIGIN = np.array([-0.5, -0.5])
SHAPE = (int(11.5 / RES), int(14.0 / RES))   # rows (y), cols (x)
ROBOT_RADIUS = 0.40

PLACES = {  # semantic place -> navigation goal (x, y)
    "lab_a": (2.6, 7.8), "lab_b": (9.9, 7.8), "corridor": (6.25, 7.0), "lobby": (6.25, 1.6),
    "charging": (11.3, 0.95),
}
PLACE_WORDS = {
    "lab_a": ["실험실 a", "실험실a", "a실험실", "합성실", "lab a", "laba", "synthesis"],
    "lab_b": ["실험실 b", "실험실b", "b실험실", "분석실", "lab b", "labb", "analysis"],
    "corridor": ["복도", "corridor", "hallway"],
    "charging": ["충전", "대기", "charging", "dock"],
    "lobby": ["로비", "lobby", "entrance", "입구"],
}
OBJECT_WORDS = {
    "reagent bottle": ["시약병", "reagent"], "beaker": ["비커", "beaker"], "microscope": ["현미경", "microscope"],
    "first aid kit": ["구급", "first aid"], "toolbox": ["공구", "toolbox"], "spray bottle": ["분무", "스프레이", "spray"],
    "plastic bottle": ["플라스틱", "세제", "plastic bottle", "jug"], "test tube rack": ["시험관", "test tube"],
    "bunsen burner": ["분젠", "버너", "bunsen"], "fire extinguisher": ["소화기", "extinguisher"],
    "desk lamp": ["스탠드", "조명", "lamp"],
}
DOOR_APPROACH = {"door_a": (5.85, 7.0, math.pi), "door_b": (6.65, 7.0, 0.0)}      # corridor side, facing the door
DOOR_INSIDE = {"door_a": (4.05, 7.0, 0.0), "door_b": (8.45, 7.0, math.pi)}         # room side, facing the door


# ---------------------------------------------------------------------- language
def parse_command(text: str):
    """Rule-based command parser (no LLM): returns ('place', key) or ('object', cls) or None."""
    t = text.lower().strip()
    for key, words in PLACE_WORDS.items():
        if any(w in t for w in words):
            return ("place", key)
    for cls, words in OBJECT_WORDS.items():
        if any(w in t for w in words):
            return ("object", cls)
    m = re.search(r"\(?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)?", t)
    if m:
        return ("xy", (float(m.group(1)), float(m.group(2))))
    return None


def room_of(x, y):
    for r, (x0, y0, x1, y1) in scene.ROOMS.items():
        if x0 <= x <= x1 and y0 <= y <= y1:
            return r
    return "outside"


# ---------------------------------------------------------------------- occupancy grid
class OccupancyGrid:
    def __init__(self):
        self.logodds = np.zeros(SHAPE, np.float32)
        self.l_occ, self.l_free, self.l_clip = 0.85, -0.4, 5.0

    def to_cell(self, xy):
        xy = np.asarray(xy, float)
        c = np.floor((xy - ORIGIN) / RES).astype(int)
        return c[..., 1], c[..., 0]  # row, col

    def to_world(self, r, c):
        return ORIGIN[0] + (c + 0.5) * RES, ORIGIN[1] + (r + 0.5) * RES

    def inside(self, r, c):
        return (r >= 0) & (r < SHAPE[0]) & (c >= 0) & (c < SHAPE[1])

    def integrate(self, pose, angles, ranges, max_range=8.0):
        x, y, yaw = pose
        hit = np.isfinite(ranges) & (ranges < max_range)
        rr = np.where(hit, ranges, max_range)
        steps = np.arange(0, max_range, RES * 0.5)
        a = angles + yaw
        # free space along each beam (up to the hit)
        d = steps[None, :]
        valid = d < (rr[:, None] - RES)
        px = x + np.cos(a)[:, None] * d
        py = y + np.sin(a)[:, None] * d
        r, c = self.to_cell(np.stack([px[valid], py[valid]], -1))
        ok = self.inside(r, c)
        free = np.unique(r[ok] * SHAPE[1] + c[ok])
        self.logodds.flat[free] += self.l_free
        hx, hy = x + np.cos(a[hit]) * ranges[hit], y + np.sin(a[hit]) * ranges[hit]
        r, c = self.to_cell(np.stack([hx, hy], -1))
        ok = self.inside(r, c)
        occ = np.unique(r[ok] * SHAPE[1] + c[ok])
        self.logodds.flat[occ] += self.l_occ - self.l_free * 0  # occupied evidence
        np.clip(self.logodds, -self.l_clip, self.l_clip, out=self.logodds)

    @property
    def prob(self):
        return 1 / (1 + np.exp(-self.logodds))

    def occupied(self):
        return self.logodds > 0.6

    def known(self):
        return np.abs(self.logodds) > 0.3

    def free(self):
        return self.logodds < -0.3


def gt_occupancy(lab):
    """Ground-truth 2D occupancy at LiDAR height by dense ray casting from many free positions is costly;
    instead rasterise the environment collision geoms (groups 0/4) intersecting z in [0.05, 1.8]."""
    import mujoco
    m, d = lab.model, lab.data
    occ = np.zeros(SHAPE, bool)
    ys, xs = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    wx, wy = ORIGIN[0] + (xs + 0.5) * RES, ORIGIN[1] + (ys + 0.5) * RES
    for g in range(m.ngeom):
        if m.geom_group[g] not in (0, 4) or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        if lab.geom_obj[g] == -1:
            continue
        pos, R, half = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
        zlo = pos[2] - abs(R[2]) @ half
        zhi = pos[2] + abs(R[2]) @ half
        if zhi < 0.05 or zlo > 1.8 or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue
        lx = (wx - pos[0]) * R[0, 0] + (wy - pos[1]) * R[1, 0]
        ly = (wx - pos[0]) * R[0, 1] + (wy - pos[1]) * R[1, 1]
        occ |= (np.abs(lx) <= half[0]) & (np.abs(ly) <= half[1])
    return occ


# ---------------------------------------------------------------------- planning
_BUILDING = None


def _building_mask():
    global _BUILDING
    if _BUILDING is None:
        m = np.zeros(SHAPE, bool)
        r0, c0 = int((0.0 - ORIGIN[1]) / RES), int((0.0 - ORIGIN[0]) / RES)
        r1, c1 = int((10.0 - ORIGIN[1]) / RES), int((12.5 - ORIGIN[0]) / RES)
        m[r0:r1, c0:c1] = True
        _BUILDING = m
    return _BUILDING


def plan_astar(grid: OccupancyGrid, start, goal, unknown_ok=True, radius=ROBOT_RADIUS):
    occ = grid.occupied() | ~_building_mask()
    if not unknown_ok:
        occ = occ | ~grid.known()
    dist = ndimage.distance_transform_edt(~occ) * RES
    blocked = dist < radius
    sr, sc = grid.to_cell(start)
    gr, gc = grid.to_cell(goal)
    k = 10  # free the start neighbourhood (robot may already be inside the inflation band after a stall)
    blocked[max(sr - k, 0):sr + k + 1, max(sc - k, 0):sc + k + 1] &= dist[max(sr - k, 0):sr + k + 1, max(sc - k, 0):sc + k + 1] < 0.2
    if blocked[gr, gc]:
        return None
    cost_extra = 2.0 * np.exp(-(dist - radius) / 0.25) + 1.5 * (~grid.known())
    H, Wd = SHAPE
    g = np.full(SHAPE, np.inf)
    parent = -np.ones(SHAPE, np.int64)
    g[sr, sc] = 0
    pq = [(0.0, sr, sc)]
    nbr = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    closed = np.zeros(SHAPE, bool)
    while pq:
        _, r, c = heapq.heappop(pq)
        if closed[r, c]:
            continue
        closed[r, c] = True
        if r == gr and c == gc:
            break
        for dr, dc, w in nbr:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < H and 0 <= nc < Wd) or blocked[nr, nc] or closed[nr, nc]:
                continue
            ng = g[r, c] + w * (1 + cost_extra[nr, nc])
            if ng < g[nr, nc]:
                g[nr, nc] = ng
                parent[nr, nc] = r * Wd + c
                heapq.heappush(pq, (ng + math.hypot(nr - gr, nc - gc), nr, nc))
    if not closed[gr, gc]:
        return None
    path, cur = [], gr * Wd + gc
    while cur >= 0:
        r, c = divmod(cur, Wd)
        path.append(grid.to_world(r, c))
        if r == sr and c == sc:
            break
        cur = parent[r, c]
    path = np.array(path[::-1])
    return np.vstack([path[::4], path[-1:]]) if len(path) > 4 else path


def nearest_free(grid: OccupancyGrid, xy, radius=ROBOT_RADIUS, max_search=2.0):
    """Snap an unreachable click target to the nearest traversable known-free cell."""
    occ = grid.occupied()
    dist = ndimage.distance_transform_edt(~occ) * RES
    ok = (dist >= radius + 0.05) & grid.free()
    r, c = grid.to_cell(xy)
    rr, cc = np.nonzero(ok)
    if len(rr) == 0:
        return None
    d2 = (rr - r) ** 2 + (cc - c) ** 2
    i = int(np.argmin(d2))
    if math.sqrt(d2[i]) * RES > max_search:
        return None
    return grid.to_world(rr[i], cc[i])


# ---------------------------------------------------------------------- object memory
@dataclass
class MemoryItem:
    id: int
    cls: str
    pos: np.ndarray
    conf: float
    room: str
    first_seen: float
    last_seen: float
    n_obs: int = 1
    observations: list = field(default_factory=list)  # (time, cam, box, mask_area)


class ObjectMemory:
    def __init__(self, assoc_radius=0.15):
        self.items: list[MemoryItem] = []
        self.assoc_radius = assoc_radius

    def update(self, cls, pos, conf, t, box=None, mask_area=0, cam="head_rgbd"):
        pos = np.asarray(pos, float)
        best, bd = None, self.assoc_radius
        for it in self.items:
            if it.cls == cls:
                dd = np.linalg.norm(it.pos[:2] - pos[:2])
                if dd < bd:
                    best, bd = it, dd
        if best is None:
            best = MemoryItem(len(self.items) + 1, cls, pos, conf, room_of(*pos[:2]), t, t)
            self.items.append(best)
        else:  # confidence-weighted running average of the position
            w = conf / (best.conf * best.n_obs + conf)
            best.pos = (1 - w) * best.pos + w * pos
            best.n_obs += 1
            best.conf = max(best.conf, conf)
            best.last_seen = t
            best.room = room_of(*best.pos[:2])
        best.observations.append((t, cam, None if box is None else [round(v, 1) for v in box], int(mask_area)))
        return best

    def query(self, cls=None, room=None):
        return [it for it in self.items if (cls is None or it.cls == cls) and (room is None or it.room == room)]

    def table(self):
        import pandas as pd
        return pd.DataFrame([{"id": it.id, "class": it.cls, "x": round(it.pos[0], 3), "y": round(it.pos[1], 3),
                              "z": round(it.pos[2], 3), "room": it.room, "conf": round(it.conf, 2),
                              "n_obs": it.n_obs, "last_seen_s": round(it.last_seen, 1)} for it in self.items])


# ---------------------------------------------------------------------- navigator
class Navigator:
    def __init__(self, lab, grid: OccupancyGrid | None = None, memory: ObjectMemory | None = None,
                 localization: str = "slam"):
        """localization: 'slam' (LiDAR SLAM pose for mapping, planning and control) or
        'known' (simulator pose = Known-pose Mapping, used as a reference)."""
        self.lab = lab
        self.grid = grid or OccupancyGrid()
        self.memory = memory or ObjectMemory()
        self.localization = localization
        self.slam = None
        lab.viewer_nav = self
        self.gt_traj = []
        if localization == "slam":
            from slam import LidarSLAM
            self.slam = LidarSLAM(self.grid, lab.gt_pose())   # initial pose defines the map frame
        self.trajectory, self.odom_traj, self.log = [], [], []
        self.frame_cb = None          # callable(nav) for video frames
        self.frame_every = 0.1        # s
        self._t_frame = -1.0
        self._t_scan = -1.0
        self.last_path = None
        self.accel, self.alpha = 0.8, 1.5      # m/s^2, rad/s^2 (lowered while carrying an object)

    def reinit_pose(self, base_pose):
        """Re-initialise localisation when the robot is placed at a known pose (e.g. returned to the dock)."""
        self._t_scan = self._t_frame = -1.0
        if self.slam is not None:
            self.slam.pose = np.array(base_pose, float)
            self.slam.odom_only = np.array(base_pose, float)
            self.slam._odom_prev = None

    # pose
    def pose(self):
        """Drive-point (axle) pose used by the planner/controller."""
        return self.slam.drive_pose() if self.slam is not None else self.lab.drive_pose()

    def base_pose(self):
        return tuple(self.slam.pose) if self.slam is not None else self.lab.gt_pose()

    def camera_pose(self, cam="head_rgbd"):
        """Camera pose in the map frame: estimated base pose x camera-in-base (joint kinematics)."""
        pos, R = self.lab.camera_pose(cam)
        if self.slam is None:
            return pos, R
        gx, gy, gth = self.lab.gt_pose()
        ex, ey, eth = self.slam.pose
        Rg = np.array([[math.cos(gth), -math.sin(gth), 0], [math.sin(gth), math.cos(gth), 0], [0, 0, 1]])
        Re = np.array([[math.cos(eth), -math.sin(eth), 0], [math.sin(eth), math.cos(eth), 0], [0, 0, 1]])
        p_b = Rg.T @ (pos - np.array([gx, gy, 0.0]))     # camera position in the base frame (kinematics)
        R_b = Rg.T @ R
        return Re @ p_b + np.array([ex, ey, 0.0]), Re @ R_b

    # sensing
    def scan(self):
        ang, rng = self.lab.lidar()
        if self.slam is not None:
            self.slam.update(self.lab.odom, ang, rng, self.lab.data.time)
        else:
            self.grid.integrate(self.lab.gt_pose(), ang, rng)   # Known-pose Mapping
        return ang, rng

    def _tick(self):
        t = self.lab.data.time
        if t < self._t_scan or t < self._t_frame:     # simulation clock restarted (lab.reset) -> restart timers
            self._t_scan = self._t_frame = -1.0
        if t - self._t_scan >= 0.2:
            self.scan()
            self._t_scan = t
            self.trajectory.append((t, *self.pose()))
            self.gt_traj.append((t, *self.lab.gt_pose()))
            self.odom_traj.append((t, *self.lab.odom))
        if self.frame_cb is not None and t - self._t_frame >= self.frame_every:
            self._t_frame = t
            self.frame_cb(self)

    def wait(self, seconds):
        n = int(seconds / self.lab.model.opt.timestep)
        for i in range(n):
            self.lab.drive(0, 0)
            self.lab.step()
            if i % 10 == 0:
                self._tick()

    # control
    def rotate_to(self, yaw_goal, tol=0.05, timeout=12.0):
        t0 = self.lab.data.time
        while self.lab.data.time - t0 < timeout:
            err = _wrap(yaw_goal - self.pose()[2])
            if abs(err) < tol:
                break
            self.lab.drive(0, float(np.clip(1.8 * err, -0.8, 0.8)), accel=self.accel, alpha=self.alpha, dt=0.02)
            self.lab.step(10)
            self._tick()
        self.lab.stop(200)

    def follow(self, path, v_max=0.5, lookahead=0.45, goal_tol=0.12, timeout=None, check_blocked=True):
        lab = self.lab
        t0 = lab.data.time
        if timeout is None:
            timeout = 15.0 + 4.0 * float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        i = 0
        hist = []
        while lab.data.time - t0 < timeout:
            x, y, yaw = self.pose()
            p = np.array([x, y])
            if np.linalg.norm(path[-1] - p) < goal_tol:
                lab.stop(250)
                return True
            while i < len(path) - 1 and np.linalg.norm(path[i] - p) < lookahead:
                i += 1
            tx, ty = path[i]
            err = _wrap(math.atan2(ty - y, tx - x) - yaw)
            dgoal = np.linalg.norm(path[-1] - p)
            if abs(err) > 0.7:
                v, w = 0.0, float(np.clip(2.0 * err, -0.9, 0.9))
            else:
                v = min(v_max, 0.6 * dgoal + 0.08) * max(0.2, math.cos(err))
                w = float(np.clip(2.2 * err, -0.9, 0.9))
            lab.drive(v, w, accel=self.accel, alpha=self.alpha, dt=0.02)
            lab.step(10)
            self._tick()
            hist.append((lab.data.time, x, y, yaw))
            if len(hist) > 200:  # no progress for ~4 s (position and heading) -> give up, re-plan
                t_, x_, y_, yaw_ = hist[-200]
                if math.hypot(x - x_, y - y_) < 0.05 and abs(_wrap(yaw - yaw_)) < 0.1:
                    self.log.append({"t": round(lab.data.time, 1), "event": "stalled", "at": [round(x, 2), round(y, 2)]})
                    lab.stop(200)
                    return False
            if check_blocked and self._blocked_ahead():
                lab.stop(200)
                return False
        lab.stop(200)
        return False

    def _blocked_ahead(self, dist=0.42, half_angle=0.35):
        ang, rng = self.lab.lidar(n=90)
        sel = np.abs(ang) < half_angle
        return bool(np.any(rng[sel] < dist))

    # doors
    def door_closed(self, door):
        hx, hy = scene.DOORS[door]["hinge"]
        cx, cy = hx, hy + scene.DOORS[door]["dir"] * scene.DOORS[door]["width"] / 2
        x, y, yaw = self.base_pose()   # LiDAR is mounted at the base origin
        a = _wrap(math.atan2(cy - y, cx - x) - yaw)
        ang, rng = self.lab.lidar(n=360)
        sel = np.abs(_wrap(ang - a)) < 0.12
        expected = math.hypot(cx - x, cy - y)
        return bool(np.nanmin(rng[sel]) < expected + 0.15), float(np.nanmin(rng[sel])), expected

    def cross_door(self, door, entering: bool):
        """Go to the aligned point in front of the door, open it if closed (scripted opener), and drive
        straight through along the door normal."""
        a = DOOR_APPROACH[door] if entering else DOOR_INSIDE[door]
        b = DOOR_INSIDE[door] if entering else DOOR_APPROACH[door]
        if not self._goto_simple(a[:2]):
            return False
        self.rotate_to(a[2])
        closed, r, exp = self.door_closed(door)
        self.log.append({"t": round(self.lab.data.time, 1), "event": "door_check", "door": door,
                         "lidar_range": round(r, 2), "door_dist": round(exp, 2), "closed": closed})
        if closed:
            self.lab.set_door(door, True, wait=False)   # scripted automatic-door opener, not manipulation
            self.log.append({"t": round(self.lab.data.time, 1), "event": "door_opener_triggered", "door": door,
                             "note": "scripted automatic-door actuator"})
            self.wait(3.0)
            closed, r, exp = self.door_closed(door)
            self.log.append({"t": round(self.lab.data.time, 1), "event": "door_verify", "door": door,
                             "lidar_range": round(r, 2), "open": not closed})
            if closed:
                return False
        line = np.linspace(np.array(a[:2]), np.array(b[:2]), 8)
        self.lab.viewer_path, self.lab.viewer_goal = line, b[:2]
        ok = self.follow(line, v_max=0.35, lookahead=0.3)
        for _ in range(3):
            self.scan()
        return ok

    def goto(self, goal, final_yaw=None, v_max=0.5):
        """Room-aware navigation: exit / enter labs through their doors, A* everywhere else."""
        goal = np.asarray(goal, float)
        t0 = self.lab.data.time
        rs = room_of(*self.pose()[:2])
        rg = room_of(*goal)
        for door, d in scene.DOORS.items():
            if rs == d["room"] and rg != d["room"]:
                if not self.cross_door(door, entering=False):
                    return self._fail(goal)
        for door, d in scene.DOORS.items():
            if rg == d["room"] and rs != d["room"]:
                if not self.cross_door(door, entering=True):
                    return self._fail(goal)
        ok = self._goto_simple(goal, v_max=v_max)
        if not ok:
            return self._fail(goal)
        if final_yaw is not None:
            self.rotate_to(final_yaw)
        x, y, _ = self.pose()
        self.log.append({"t": round(self.lab.data.time, 1), "event": "arrived", "goal": goal.round(2).tolist(),
                         "err_m": round(float(np.hypot(x - goal[0], y - goal[1])), 3),
                         "duration_s": round(self.lab.data.time - t0, 1)})
        return True

    def dock(self, target_xy, yaw, standoff=0.55, min_clear=0.36, v_max=0.5):
        """Close approach to a work surface: plan to a free pre-dock point, align, then drive straight in.
        The straight segment ignores the inflated map (the robot's footprint is not a circle) but stops if
        the LiDAR sees anything closer than `min_clear` in front of the base."""
        f = np.array([math.cos(yaw), math.sin(yaw)])
        tgt = np.asarray(target_xy, float)
        pre = tgt - standoff * f
        if not self.goto(pre, final_yaw=yaw, v_max=v_max):
            return False
        line = np.linspace(self.pose()[:2], tgt, 6)
        lab = self.lab
        t0 = lab.data.time
        while lab.data.time - t0 < 15:
            x, y, th = self.pose()
            d = float(np.dot(tgt - np.array([x, y]), f))
            ang, rng = lab.lidar(n=90)
            if d < 0.01 or np.nanmin(rng[np.abs(ang) < 0.5]) < min_clear:
                break
            lat = float(np.cross(f, tgt - np.array([x, y])))
            err = _wrap(yaw - th) + 1.5 * lat
            lab.drive(min(0.15, 0.8 * d + 0.03), float(np.clip(1.5 * err, -0.4, 0.4)), accel=self.accel,
                      alpha=self.alpha, dt=0.02)
            lab.step(10)
            self._tick()
        lab.stop(250)
        self.rotate_to(yaw, tol=0.02)
        x, y, _ = self.pose()
        self.log.append({"t": round(lab.data.time, 1), "event": "docked", "target": np.round(tgt, 2).tolist(),
                         "err_m": round(float(np.hypot(x - tgt[0], y - tgt[1])), 3)})
        return True

    def backoff(self, dist=0.4, v=0.15):
        """Reverse straight (used after working at a bench, before turning)."""
        x0, y0, _ = self.pose()
        t0 = self.lab.data.time
        while math.hypot(self.pose()[0] - x0, self.pose()[1] - y0) < dist and self.lab.data.time - t0 < 10:
            self.lab.drive(-v, 0, accel=self.accel, alpha=self.alpha, dt=0.02)
            self.lab.step(10)
            self._tick()
        self.lab.stop(200)

    def _fail(self, goal):
        self.log.append({"t": round(self.lab.data.time, 1), "event": "failed", "goal": np.round(goal, 2).tolist()})
        return False

    def _goto_simple(self, goal, v_max=0.5, attempts=4):
        goal = np.asarray(goal, float)
        for attempt in range(attempts):
            for _ in range(2):
                self.scan()
            start = self.pose()[:2]
            if np.linalg.norm(goal - start) < 0.15:
                return True
            path = plan_astar(self.grid, start, goal)
            if path is None:
                path = plan_astar(self.grid, start, goal, radius=0.34)
            if path is None:
                self.log.append({"t": round(self.lab.data.time, 1), "event": "no_path", "goal": goal.round(2).tolist()})
                return False
            self.last_path = path
            self.lab.viewer_path, self.lab.viewer_goal = path, goal
            self.log.append({"t": round(self.lab.data.time, 1), "event": "plan", "goal": goal.round(2).tolist(),
                             "length_m": round(float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))), 2)})
            if self.follow(path, v_max=v_max):
                return True
            # back off a little before re-planning (helps after a stall near obstacles)
            for _ in range(250):
                self.lab.drive(-0.15, 0, dt=0.004)
                self.lab.step(2)
            self.lab.stop(150)
        return False


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def map_accuracy(grid: OccupancyGrid, gt_occ: np.ndarray):
    """Map quality vs GT occupancy: coverage of the building, accuracy on known cells (1-cell tolerance),
    and recall of GT obstacle surfaces that border observed free space."""
    building = np.zeros(SHAPE, bool)
    r0, c0 = grid.to_cell((0.08, 0.08))
    r1, c1 = grid.to_cell((12.42, 9.92))
    building[r0:r1, c0:c1] = True
    known = grid.known() & building
    pred_occ = grid.occupied()
    gt_d = ndimage.binary_dilation(gt_occ, iterations=1)
    gt_e = ndimage.binary_erosion(gt_occ, iterations=1)
    correct = np.where(pred_occ, gt_d, ~gt_e)
    surface = gt_occ & ndimage.binary_dilation(grid.free() & building, iterations=1)
    pred_d = ndimage.binary_dilation(pred_occ, iterations=1)
    free_space = ~gt_occ & building
    return {"coverage_free_space": float((known & free_space).sum() / free_space.sum()),
            "accuracy_known": float(correct[known].mean()),
            "occ_precision": float(gt_d[known & pred_occ].mean()) if (known & pred_occ).any() else 0.0,
            "surface_recall": float(pred_d[surface].mean()) if surface.any() else 0.0}


def evaluate_navigation(nav: Navigator, goals: dict):
    """Drive to each named goal in sequence; record success, time, final error and path length."""
    import pandas as pd
    rows = []
    for name, g in goals.items():
        t0 = nav.lab.data.time
        n_log = len(nav.log)
        traj0 = len(nav.trajectory)
        ok = nav.goto(g)
        x, y, _ = nav.lab.drive_pose()
        tr = np.array(nav.trajectory[traj0:])[:, 1:3] if len(nav.trajectory) > traj0 + 1 else np.zeros((1, 2))
        doors = [e for e in nav.log[n_log:] if e["event"] == "door_opener_triggered"]
        rows.append({"goal": name, "x": g[0], "y": g[1], "success": ok, "time_s": round(nav.lab.data.time - t0, 1),
                     "final_err_m": round(float(np.hypot(x - g[0], y - g[1])), 3),
                     "driven_m": round(float(np.sum(np.linalg.norm(np.diff(tr, axis=0), axis=1))), 2),
                     "doors_opened": len(doors),
                     "replans": sum(e["event"] == "plan" for e in nav.log[n_log:]) - 1})
    return pd.DataFrame(rows)


def goal_status(grid: OccupancyGrid, goal, radius=ROBOT_RADIUS):
    """Classify a clicked goal: 'ok' (observed free with clearance), else the reason it is not drivable."""
    r, c = grid.to_cell(goal)
    if not (0 <= r < SHAPE[0] and 0 <= c < SHAPE[1]) or not _building_mask()[r, c]:
        return "outside building"
    if grid.occupied()[r, c]:
        return "occupied"
    if not grid.free()[r, c]:
        return "unobserved (e.g. inside furniture)"
    dist = ndimage.distance_transform_edt(~grid.occupied()) * RES
    if dist[r, c] < radius:
        return f"too close to obstacles ({dist[r, c]:.2f} m < {radius} m)"
    return "ok"
