"""Independent pre-trained vision models: YOLOE (detection + instance segmentation), SAM 2 (prompted
segmentation) and RGB-D back-projection for 3D object localisation.

Nothing here reads simulator ground truth: inputs are only RGB, depth and camera calibration.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from dataset import CLASSES

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "weights"

# Zero-shot prompt sets (prompt text -> semantic class)
PROMPTS_NAMES = {c: c for c in CLASSES}
PROMPTS_DESCRIPTIVE = {
    "brown glass bottle": "reagent bottle", "small glass bottle": "reagent bottle", "glass jar": "reagent bottle",
    "glass beaker": "beaker", "measuring cylinder": "beaker", "test tube rack": "test tube rack",
    "bunsen burner": "bunsen burner", "plastic jug": "plastic bottle", "detergent bottle": "plastic bottle",
    "spray bottle": "spray bottle", "microscope": "microscope", "first aid kit": "first aid kit",
    "toolbox": "toolbox", "desk lamp": "desk lamp", "fire extinguisher": "fire extinguisher",
}


class Detector:
    """YOLOE wrapper returning detections in terms of the project classes."""

    def __init__(self, weights: str | Path = W / "yoloe_lab_best.pt", prompts: dict | None = None, conf=0.25,
                 imgsz=640, device=0):
        from ultralytics import YOLOE
        self.model = YOLOE(str(weights))
        self.prompts = prompts
        if prompts is not None:
            import os
            names = list(prompts)
            cwd = os.getcwd()
            os.chdir(W)  # ultralytics looks for / downloads the MobileCLIP text encoder in the cwd
            try:
                self.model.set_classes(names, self.model.get_text_pe(names))
            finally:
                os.chdir(cwd)
            self.map = [prompts[n] for n in names]
        else:  # fine-tuned model: its own class names are the project classes
            self.map = [self.model.names[i] for i in range(len(self.model.names))]
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.last_ms = 0.0

    def __call__(self, rgb: np.ndarray, conf=None):
        t = time.perf_counter()
        r = self.model.predict(rgb, conf=conf if conf is not None else self.conf, imgsz=self.imgsz,
                               verbose=False, device=self.device, retina_masks=True)[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.last_ms = (time.perf_counter() - t) * 1000
        dets = []
        if r.boxes is None or len(r.boxes) == 0:
            return dets
        masks = r.masks.data.cpu().numpy().astype(bool) if r.masks is not None else None
        for i, (b, s, c) in enumerate(zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                          r.boxes.cls.cpu().numpy().astype(int))):
            dets.append({"cls": self.map[c], "conf": float(s), "box": b.tolist(),
                         "mask": masks[i] if masks is not None else None})
        return _class_nms(dets)


def _class_nms(dets, iou_thr=0.6):
    """Several prompts can map to one class -> suppress duplicate boxes within a class."""
    dets = sorted(dets, key=lambda d: -d["conf"])
    keep = []
    for d in dets:
        if all(d["cls"] != k["cls"] or box_iou(d["box"], k["box"]) < iou_thr for k in keep):
            keep.append(d)
    return keep


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


class Segmenter:
    """SAM 2.1 (base) prompted with a user box (drag selection) and/or points."""

    def __init__(self, weights: str | Path = W / "sam2.1_b.pt", device=0):
        from ultralytics import SAM
        self.model = SAM(str(weights))
        self.device = device
        self.last_ms = 0.0

    def __call__(self, rgb, box=None, points=None, labels=None):
        t = time.perf_counter()
        kw = {}
        if box is not None:
            kw["bboxes"] = [list(map(float, box))]
        if points is not None:
            kw["points"] = points
            kw["labels"] = labels if labels is not None else [1] * len(points)
        r = self.model(rgb, verbose=False, device=self.device, **kw)[0]
        self.last_ms = (time.perf_counter() - t) * 1000
        if r.masks is None:
            return None
        m = r.masks.data.cpu().numpy().astype(bool)
        return m[0] if len(m) else None


def backproject(depth, K, pos, R, mask=None, stride=1):
    h, w = depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride]
    keep = (z > 0.05) & (z < 15)
    if mask is not None:
        keep &= mask[::stride, ::stride]
    u, v, z = u[keep], v[keep], z[keep]
    pc = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    return pc @ np.asarray(R).T + np.asarray(pos)


def localize(mask, depth, K, cam_pos, cam_R, erode=2):
    """3D position of a segmented object from RGB-D.

    Returns dict with the visible-surface centroid, a centre estimate corrected with a cylinder prior
    (the visible surface of a convex object lies ~pi/4*r in front of its axis), extent and the point cloud.
    """
    import cv2
    if mask is None or mask.sum() < 10:
        return None
    m = mask.astype(np.uint8)
    if erode and m.sum() > 200:  # drop boundary pixels that mix foreground/background depth
        m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=erode)
    pts = backproject(depth, K, cam_pos, cam_R, m.astype(bool))
    if len(pts) < 10:
        return None
    # robust: drop depth outliers (background bleeding)
    d = np.linalg.norm(pts - cam_pos, axis=1)
    med = np.median(d)
    pts = pts[np.abs(d - med) < 0.25]
    surf = np.median(pts, axis=0)
    view = surf - np.asarray(cam_pos)
    view[2] = 0
    view /= max(np.linalg.norm(view), 1e-6)
    lateral = np.array([-view[1], view[0], 0])
    proj = pts @ lateral
    radius = 0.5 * (np.percentile(proj, 95) - np.percentile(proj, 5))
    center = surf + view * (np.pi / 4) * radius
    zlo, zhi = np.percentile(pts[:, 2], 2), np.percentile(pts[:, 2], 98)
    center[2] = 0.5 * (zlo + zhi)
    surf_c = surf.copy()
    return {"surface": surf_c, "center": center, "radius": float(radius), "height": float(zhi - zlo),
            "points": pts}
