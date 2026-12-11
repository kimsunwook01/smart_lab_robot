"""Notebook visualisation, minimal interaction widgets (ipympl) and demo-video recording."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import navigation as N
import scene

ROOT = Path(__file__).resolve().parent.parent
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
CLASS_COLORS = {c: tuple(int(v * 255) for v in matplotlib.colormaps["tab20"](i)[:3])
                for i, c in enumerate(["reagent bottle", "beaker", "test tube rack", "bunsen burner", "plastic bottle",
                                       "spray bottle", "microscope", "first aid kit", "toolbox", "desk lamp",
                                       "fire extinguisher"])}


def setup_matplotlib():
    from matplotlib import font_manager
    try:
        font_manager.fontManager.addfont(FONT_PATH)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT_PATH).get_name()
    except Exception:
        pass
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110


def _font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()


def put_text(img, text, xy, size=18, color=(255, 255, 255), bg=(0, 0, 0)):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    f = _font(size)
    x, y = xy
    l, t, r, b = dr.textbbox((x, y), text, font=f)
    if bg is not None:
        dr.rectangle((l - 4, t - 3, r + 4, b + 3), fill=bg)
    dr.text((x, y), text, font=f, fill=color)
    return np.array(im)


# ---------------------------------------------------------------------- perception overlays
def draw_detections(rgb, dets, alpha=0.45, show_conf=True):
    out = rgb.copy()
    for d in dets:
        col = np.array(CLASS_COLORS.get(d["cls"], (255, 0, 0)))
        if d.get("mask") is not None:
            m = d["mask"]
            out[m] = (out[m] * (1 - alpha) + col * alpha).astype(np.uint8)
        x0, y0, x1, y1 = map(int, d["box"])
        cv2.rectangle(out, (x0, y0), (x1, y1), tuple(int(c) for c in col), 2)
    for d in dets:
        x0, y0 = int(d["box"][0]), int(d["box"][1])
        label = d["cls"] + (f" {d['conf']:.2f}" if show_conf else "")
        out = put_text(out, label, (x0, max(0, y0 - 18)), 12, (255, 255, 255),
                       tuple(int(c) for c in CLASS_COLORS.get(d["cls"], (255, 0, 0))))
    return out


def draw_mask(rgb, mask, box=None, color=(0, 255, 120)):
    out = rgb.copy()
    if mask is not None:
        out[mask] = (out[mask] * 0.45 + np.array(color) * 0.55).astype(np.uint8)
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, color, 2)
    if box is not None:
        x0, y0, x1, y1 = map(int, box)
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 220, 0), 2)
    return out


def depth_colormap(depth, vmax=5.0):
    d = np.clip(depth / vmax, 0, 1)
    return (matplotlib.colormaps["turbo"](d)[..., :3] * 255).astype(np.uint8)


# ---------------------------------------------------------------------- maps
def map_image(grid: N.OccupancyGrid, scale=2):
    """Occupancy grid as RGB (white free, black occupied, grey unknown), row 0 = top (max y)."""
    p = grid.prob
    img = np.full(p.shape + (3,), 150, np.uint8)
    img[grid.free()] = (245, 245, 245)
    img[grid.occupied()] = (30, 30, 30)
    img = img[::-1]
    return cv2.resize(img, (img.shape[1] * scale, img.shape[0] * scale), interpolation=cv2.INTER_NEAREST)


def world_to_map_px(xy, scale=2):
    xy = np.atleast_2d(xy)
    c = (xy[:, 0] - N.ORIGIN[0]) / N.RES * scale
    r = (N.SHAPE[0] - (xy[:, 1] - N.ORIGIN[1]) / N.RES) * scale
    return np.stack([c, r], 1).astype(int)


def minimap(nav: N.Navigator, scale=2, goal=None):
    img = map_image(nav.grid, scale)
    if len(nav.trajectory) > 1:
        pts = world_to_map_px(np.array(nav.trajectory)[:, 1:3], scale)
        cv2.polylines(img, [pts], False, (40, 120, 255), 2)
    if nav.last_path is not None:
        cv2.polylines(img, [world_to_map_px(nav.last_path, scale)], False, (0, 180, 0), 1)
    for it in nav.memory.items:
        (u, v), = world_to_map_px(it.pos[:2], scale)
        cv2.circle(img, (int(u), int(v)), 4, CLASS_COLORS.get(it.cls, (255, 0, 0)), -1)
    x, y, yaw = nav.lab.drive_pose()
    (u, v), = world_to_map_px((x, y), scale)
    cv2.circle(img, (int(u), int(v)), 7, (220, 30, 30), -1)
    cv2.line(img, (int(u), int(v)), (int(u + 14 * math.cos(yaw)), int(v - 14 * math.sin(yaw))), (220, 30, 30), 2)
    if goal is not None:
        (u, v), = world_to_map_px(goal[:2], scale)
        cv2.drawMarker(img, (int(u), int(v)), (255, 0, 200), cv2.MARKER_STAR, 16, 2)
    return img


def plot_map(nav: N.Navigator, ax=None, goal=None, title="", memory=True, path=True, odom=False):
    ax = ax or plt.subplots(figsize=(9, 7.5))[1]
    ext = [N.ORIGIN[0], N.ORIGIN[0] + N.SHAPE[1] * N.RES, N.ORIGIN[1], N.ORIGIN[1] + N.SHAPE[0] * N.RES]
    img = np.full(N.SHAPE, 0.6)
    img[nav.grid.free()] = 1.0
    img[nav.grid.occupied()] = 0.0
    ax.imshow(img, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1)
    for r, (x0, y0, x1, y1) in scene.ROOMS.items():
        ax.text((x0 + x1) / 2, y1 - 0.35, scene.ROOM_NAMES_KO[r], ha="center", fontsize=8, color="#555")
    if nav.trajectory:
        tr = np.array(nav.trajectory)
        ax.plot(tr[:, 1], tr[:, 2], "-", color="#2a7bd4", lw=1.6, label="주행 궤적(SLAM 추정 자세)")
    if odom and nav.odom_traj:
        od = np.array(nav.odom_traj)
        ax.plot(od[:, 1], od[:, 2], "--", color="#e07b00", lw=1.0, label="바퀴 오도메트리")
    if path and nav.last_path is not None:
        ax.plot(nav.last_path[:, 0], nav.last_path[:, 1], "-", color="#1aa34a", lw=2, label="마지막 계획 경로(A*)")
    if memory:
        for it in nav.memory.items:
            c = np.array(CLASS_COLORS.get(it.cls, (255, 0, 0))) / 255
            ax.scatter(it.pos[0], it.pos[1], s=28, color=c, edgecolor="k", lw=0.5, zorder=5)
            ax.text(it.pos[0] + 0.08, it.pos[1] + 0.06, f"{it.id}:{it.cls}", fontsize=5.5, zorder=6)
    x, y, yaw = nav.lab.drive_pose()
    ax.arrow(x, y, 0.45 * math.cos(yaw), 0.45 * math.sin(yaw), width=0.07, color="#d62728", zorder=7)
    if goal is not None:
        ax.scatter([goal[0]], [goal[1]], marker="*", s=220, color="#e377c2", edgecolor="k", zorder=8, label="목표")
    ax.set_xlim(-0.3, 12.8)
    ax.set_ylim(-0.3, 10.3)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=7)
    return ax


# ---------------------------------------------------------------------- grasp overlays
def project(points, K, cam_pos, cam_R):
    pc = (np.atleast_2d(points) - cam_pos) @ cam_R
    uv = pc[:, :2] / pc[:, 2:3]
    return np.stack([K[0, 0] * uv[:, 0] + K[0, 2], K[1, 1] * uv[:, 1] + K[1, 2]], 1), pc[:, 2]


def draw_grasps(rgb, cands, K, cam_pos, cam_R, top_k=None, highlight=None):
    out = rgb.copy()
    show = cands if top_k is None else cands[:top_k]
    for i, g in enumerate(show):
        x, a = g.R[:, 0], g.approach
        half = 0.5 * min(g.width + 0.02, 0.072)
        tips = [g.pos + s * half * x for s in (-1, 1)]
        bases = [t - 0.05 * a for t in tips]
        palm = g.pos - 0.05 * a
        wrist = g.pos - 0.12 * a
        pts, _ = project(np.array([*tips, *bases, palm, wrist]), K, cam_pos, cam_R)
        pts = pts.astype(int)
        col = (40, 220, 60) if g.feasible else (230, 50, 50)
        th = 3 if (highlight is not None and i == highlight) else 1
        if highlight is not None and i == highlight:
            col = (255, 200, 0)
        cv2.line(out, tuple(pts[0]), tuple(pts[2]), col, th)
        cv2.line(out, tuple(pts[1]), tuple(pts[3]), col, th)
        cv2.line(out, tuple(pts[2]), tuple(pts[3]), col, th)
        cv2.line(out, tuple(pts[4]), tuple(pts[5]), col, th)
        out = put_text(out, str(i), tuple(pts[5] + [3, -10]), 11, (255, 255, 255), col)
    return out


def plot_grasps_3d(obj_pts, scene_pts, cands, ax=None, top_k=6):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    if ax is None:
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection="3d")
    s = scene_pts[:: max(1, len(scene_pts) // 3000)]
    ax.scatter(s[:, 0], s[:, 1], s[:, 2], s=0.5, c="#999", alpha=0.4)
    o = obj_pts[:: max(1, len(obj_pts) // 2000)]
    ax.scatter(o[:, 0], o[:, 1], o[:, 2], s=1.5, c="#1f77b4")
    for i, g in enumerate(cands[:top_k]):
        x, a = g.R[:, 0], g.approach
        half = 0.5 * min(g.width + 0.02, 0.072)
        col = "#2ca02c" if g.feasible else "#d62728"
        for sgn in (-1, 1):
            t = g.pos + sgn * half * x
            b = t - 0.05 * a
            ax.plot(*np.stack([t, b]).T, color=col, lw=2)
        b1, b2 = g.pos - half * x - 0.05 * a, g.pos + half * x - 0.05 * a
        ax.plot(*np.stack([b1, b2]).T, color=col, lw=2)
        w = g.pos - 0.12 * a
        ax.plot(*np.stack([g.pos - 0.05 * a, w]).T, color=col, lw=1)
        ax.text(*w, str(i), fontsize=8)
    c = obj_pts.mean(0)
    r = 0.18
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - 0.12, c[2] + 0.24)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    return ax


# ---------------------------------------------------------------------- widgets (ipympl)
class MapClicker:
    """Click on the occupancy map to set a navigation goal (requires `%matplotlib widget`)."""

    def __init__(self, nav: N.Navigator, default=None):
        self.nav = nav
        self.goal = None if default is None else np.array(default, float)
        self.fig, self.ax = plt.subplots(figsize=(7.5, 6.2))
        plot_map(nav, self.ax, goal=self.goal, title="지도를 클릭해 목적지를 지정하세요")
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

    def _on_click(self, ev):
        if ev.inaxes is not self.ax or ev.xdata is None:
            return
        self.goal = np.array([ev.xdata, ev.ydata])
        self.ax.clear()
        plot_map(self.nav, self.ax, goal=self.goal, title=f"목표 ({ev.xdata:.2f}, {ev.ydata:.2f})")
        self.fig.canvas.draw_idle()


class BoxSelector:
    """Drag a rectangle on the robot's first-person image (requires `%matplotlib widget`)."""

    def __init__(self, rgb, default=None, title="드래그로 대상 물체를 선택하세요"):
        from matplotlib.widgets import RectangleSelector
        self.box = None if default is None else list(map(float, default))
        self.fig, self.ax = plt.subplots(figsize=(7, 5.3))
        self.ax.imshow(rgb)
        self.ax.set_title(title)
        self.ax.axis("off")
        if self.box is not None:
            x0, y0, x1, y1 = self.box
            self.ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="yellow", lw=2, ls="--"))
        self.sel = RectangleSelector(self.ax, self._on_select, useblit=True, button=[1], interactive=True,
                                     props=dict(edgecolor="yellow", fill=False, linewidth=2))

    def _on_select(self, e0, e1):
        self.box = [min(e0.xdata, e1.xdata), min(e0.ydata, e1.ydata), max(e0.xdata, e1.xdata), max(e0.ydata, e1.ydata)]


# ---------------------------------------------------------------------- video
class VideoRecorder:
    """Composite frames: third-person view | head camera + mini-map, with a caption bar."""

    def __init__(self, path, fps=20, size=(1280, 720)):
        self.path = Path(path)
        self.fps, self.size = fps, size
        self.frames = []
        self.caption = ""
        self.head_overlay = None   # optional RGB image to show instead of the raw head camera
        self.track_kw = {}

    def capture(self, nav: N.Navigator, goal=None):
        lab = nav.lab
        W, H = self.size
        main = lab.render_track(W - 400, H - 60, **({"distance": 4.6, "elevation": -62} | self.track_kw))
        head = self.head_overlay if self.head_overlay is not None else lab.render("head_rgbd", 400, 300)
        head = cv2.resize(head, (400, 300))
        mm = minimap(nav, scale=1, goal=goal)
        mm = cv2.resize(mm, (400, int(400 * mm.shape[0] / mm.shape[1])))
        right = np.full((H - 60, 400, 3), 25, np.uint8)
        right[:300] = head
        right[300:300 + min(mm.shape[0], H - 360)] = mm[:H - 360]
        frame = np.full((H, W, 3), 15, np.uint8)
        frame[:H - 60, :W - 400] = main
        frame[:H - 60, W - 400:] = right
        frame = put_text(frame, "머리 RGB-D 카메라", (W - 395, 4), 13)
        frame = put_text(frame, "SLAM 점유 지도 · 궤적 · 물체 기억", (W - 395, 305), 13)
        frame = put_text(frame, self.caption, (14, H - 48), 22, (255, 255, 255), None)
        frame = put_text(frame, f"t = {lab.data.time:6.1f} s", (W - 170, H - 44), 16, (200, 200, 200), None)
        self.frames.append(frame)

    def still(self, img, seconds=2.0, caption=None):
        W, H = self.size
        f = np.full((H, W, 3), 15, np.uint8)
        im = cv2.resize(img, (W, H - 60)) if img.shape[:2] != (H - 60, W) else img
        f[:H - 60] = im
        f = put_text(f, caption if caption is not None else self.caption, (14, H - 48), 22, (255, 255, 255), None)
        self.frames += [f] * int(seconds * self.fps)

    def title(self, text, sub="", seconds=2.5):
        W, H = self.size
        f = np.full((H, W, 3), 20, np.uint8)
        f = put_text(f, text, (60, H // 2 - 50), 40, (255, 255, 255), None)
        if sub:
            f = put_text(f, sub, (60, H // 2 + 10), 22, (200, 200, 200), None)
        self.frames += [f] * int(seconds * self.fps)

    def save(self, path=None, max_seconds=None):
        import imageio.v2 as imageio
        path = Path(path or self.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frames = self.frames
        if max_seconds and len(frames) > max_seconds * self.fps:
            step = len(frames) / (max_seconds * self.fps)
            frames = [frames[int(i * step)] for i in range(int(max_seconds * self.fps))]
        with imageio.get_writer(path, fps=self.fps, codec="libx264", quality=7, macro_block_size=8) as w:
            for f in frames:
                w.append_data(f)
        return path
