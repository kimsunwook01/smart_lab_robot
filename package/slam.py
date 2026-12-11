"""2D LiDAR SLAM (Hector-style scan-to-map matching with wheel-odometry prior).

Per update:
  1. prediction  - relative wheel-odometry motion since the last update is applied to the current estimate
  2. correction  - the scan is aligned to the global occupancy map by correlative search over (x, y, yaw)
                   on a likelihood field (coarse grid -> fine grid around the best coarse pose)
  3. mapping     - the scan is integrated into the log-odds occupancy grid at the corrected pose
No loop closure / pose-graph optimisation is performed (front-end SLAM only).
The simulator pose is NOT used except to set the initial pose (map origin) and for evaluation (ATE).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

import navigation as N
from robot import AXLE_X


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class LidarSLAM:
    def __init__(self, grid: N.OccupancyGrid, init_base_pose, sigma=0.08, max_range=8.0, beam_step=2):
        self.grid = grid
        self.pose = np.array(init_base_pose, float)       # LiDAR / base-origin pose estimate (x, y, yaw)
        self.sigma, self.max_range, self.beam_step = sigma, max_range, beam_step
        self._odom_prev = None
        self._field = None
        self._n = 0
        self.history = []          # (t, est x, y, yaw, odom-only x, y, yaw)
        self.odom_only = np.array(init_base_pose, float)
        self.stats = {"updates": 0, "corrections_cm": []}

    # -------------------------------------------------------------- helpers
    @staticmethod
    def odom_to_base(odom):
        x, y, th = odom   # wheel odometry tracks the axle midpoint
        return np.array([x - AXLE_X * math.cos(th), y - AXLE_X * math.sin(th), th])

    def _likelihood(self):
        occ = self.grid.occupied()
        d = ndimage.distance_transform_edt(~occ) * N.RES
        return np.exp(-0.5 * (d / self.sigma) ** 2)

    def _score(self, pts_local, poses):
        """pts_local (P,2) in the sensor frame, poses (K,3) -> score (K,)"""
        c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
        wx = poses[:, 0:1] + c[:, None] * pts_local[None, :, 0] - s[:, None] * pts_local[None, :, 1]
        wy = poses[:, 1:2] + s[:, None] * pts_local[None, :, 0] + c[:, None] * pts_local[None, :, 1]
        col = np.floor((wx - N.ORIGIN[0]) / N.RES).astype(np.int32)
        row = np.floor((wy - N.ORIGIN[1]) / N.RES).astype(np.int32)
        ok = (row >= 0) & (row < N.SHAPE[0]) & (col >= 0) & (col < N.SHAPE[1])
        v = np.zeros(row.shape, np.float32)
        v[ok] = self._field[row[ok], col[ok]]
        return v.mean(1)

    def _search(self, pts, center, dxy, nxy, dth, nth):
        g = np.arange(-nxy, nxy + 1) * dxy
        t = np.arange(-nth, nth + 1) * dth
        X, Y, T = np.meshgrid(g, g, t, indexing="ij")
        poses = np.stack([center[0] + X.ravel(), center[1] + Y.ravel(), center[2] + T.ravel()], 1)
        sc = self._score(pts, poses)
        i = int(np.argmax(sc))
        return poses[i], float(sc[i])

    # -------------------------------------------------------------- main update
    def update(self, odom, angles, ranges, t=0.0):
        base_odom = self.odom_to_base(odom)
        if self._odom_prev is not None:
            d = base_odom - self._odom_prev
            c, s = math.cos(self._odom_prev[2]), math.sin(self._odom_prev[2])
            local = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], _wrap(d[2])])   # motion in robot frame
            for p in (self.pose, self.odom_only):
                cc, ss = math.cos(p[2]), math.sin(p[2])
                p += [cc * local[0] - ss * local[1], ss * local[0] + cc * local[1], local[2]]
                p[2] = _wrap(p[2])
        self._odom_prev = base_odom
        hit = np.isfinite(ranges) & (ranges < self.max_range) & (ranges > 0.1)
        idx = np.nonzero(hit)[0][:: self.beam_step]
        pts = np.stack([ranges[idx] * np.cos(angles[idx]), ranges[idx] * np.sin(angles[idx])], 1)
        if self._n > 0 and len(pts) > 30:
            if self._field is None or self._n % 3 == 0:
                self._field = self._likelihood()
            prior = self.pose.copy()
            p1, s1 = self._search(pts, prior, 0.03, 5, 0.012, 7)
            p2, s2 = self._search(pts, p1, 0.008, 3, 0.003, 4)
            s0 = float(self._score(pts, prior[None])[0])
            if s2 > s0 and s2 > 0.25:
                self.pose = p2
                self.pose[2] = _wrap(self.pose[2])
                self.stats["corrections_cm"].append(100 * float(np.hypot(*(p2[:2] - prior[:2]))))
        self.grid.integrate(tuple(self.pose), angles, ranges)
        self._n += 1
        self.stats["updates"] += 1
        self.history.append((t, *self.pose, *self.odom_only))
        return self.pose

    def drive_pose(self):
        x, y, th = self.pose
        return x + AXLE_X * math.cos(th), y + AXLE_X * math.sin(th), th


def ate(history, gt):
    """Absolute trajectory error (RMSE, m) of estimated and odometry-only trajectories vs GT.
    history rows: (t, x, y, yaw, ox, oy, oyaw); gt rows: (t, x, y, yaw) sampled at the same times."""
    h, g = np.asarray(history), np.asarray(gt)
    e = np.hypot(h[:, 1] - g[:, 1], h[:, 2] - g[:, 2])
    o = np.hypot(h[:, 4] - g[:, 1], h[:, 5] - g[:, 2])
    ey = np.abs(_wrap(h[:, 3] - g[:, 3]))
    oy = np.abs(_wrap(h[:, 6] - g[:, 3]))
    return {"slam_ate_rmse_m": float(np.sqrt(np.mean(e ** 2))), "slam_max_err_m": float(e.max()),
            "slam_yaw_rmse_deg": float(np.degrees(np.sqrt(np.mean(ey ** 2)))),
            "odom_ate_rmse_m": float(np.sqrt(np.mean(o ** 2))), "odom_max_err_m": float(o.max()),
            "odom_yaw_rmse_deg": float(np.degrees(np.sqrt(np.mean(oy ** 2)))),
            "slam_final_err_m": float(e[-1]), "odom_final_err_m": float(o[-1]), "n": int(len(h))}
