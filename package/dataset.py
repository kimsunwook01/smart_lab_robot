"""Synthetic dataset generation from MuJoCo (auto-labelled with GT instance segmentation).

* Train/val: random object arrangements on the four lab benches, random lighting, viewpoint and occlusion.
* Test: held-out arrangements (canonical layout + unseen seeds) on a controlled grid of
  lighting x distance x occlusion, so that condition-wise performance can be analysed.

Robot base / head / objects are teleported only to compose images (no task execution).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image

from robot import SmartLab

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["reagent bottle", "beaker", "test tube rack", "bunsen burner", "plastic bottle", "spray bottle",
           "microscope", "first aid kit", "toolbox", "desk lamp", "fire extinguisher"]
CLS_ID = {c: i for i, c in enumerate(CLASSES)}
BENCHES = {  # bench name -> sides the robot can stand on (+1: south side looking north, -1: north side)
    "bench_a1": [+1], "bench_a2": [+1, -1], "bench_b1": [+1], "bench_b2": [+1, -1], "fume_hood_a": [-1]}
SURFACE = {"fume_hood_a": ((0.62, 0.3), 0.94)}   # work surface half extents / height (default: lab bench)
BENCH_HALF = (1.0, 0.47)   # metal_office_desk half extents (x, y)
BENCH_TOP = 0.79
LIGHT_LEVELS = {"bright": 1.0, "dim": 0.4, "dark": 0.15}
DIST_LEVELS = {"near": 0.55, "mid": 1.1, "far": 1.8}
MIN_PIX = 60


class Composer:
    def __init__(self, lab: SmartLab):
        self.lab = lab
        m, d = lab.model, lab.data
        self.bench_items = {b: [] for b in BENCHES}
        for name, o in lab.objects.items():
            if not o["movable"]:
                continue
            for b in BENCHES:
                bx, by = lab.objects[b]["pos"][:2]
                (hx, hy), _ = SURFACE.get(b, (BENCH_HALF, BENCH_TOP))
                if abs(o["pos"][0] - bx) < hx + 0.05 and abs(o["pos"][1] - by) < hy + 0.05:
                    self.bench_items[b].append(name)
        self.static_on_bench = {"bench_b1": ["microscope_b1", "microscope_b2", "lamp_b"]}
        self.canonical = {n: d.qpos[self._qadr(n):self._qadr(n) + 7].copy()
                          for items in self.bench_items.values() for n in items}
        self.occ_mocap = m.body("occluder").mocapid[0]

    def _qadr(self, name):
        m = self.lab.model
        return m.jnt_qposadr[m.joint(f"{name}_free").id]

    def set_obj(self, name, x, y, z, yaw):
        q = self.lab.data.qpos
        a = self._qadr(name)
        q[a:a + 3] = [x, y, z]
        q[a + 3:a + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

    def arrange(self, rng: np.random.Generator | None):
        """rng=None -> canonical layout; else random non-overlapping layout on each bench."""
        for b, items in self.bench_items.items():
            if rng is None:
                for n in items:
                    self.lab.data.qpos[self._qadr(n):self._qadr(n) + 7] = self.canonical[n]
                continue
            bx, by = self.lab.objects[b]["pos"][:2]
            (hx, hy), top = SURFACE.get(b, (BENCH_HALF, BENCH_TOP))
            placed = [np.array(self.lab.objects[s]["pos"][:2]) for s in self.static_on_bench.get(b, [])]
            for n in rng.permutation(items):
                sx, sy, _ = self.lab.objects[n]["size"]
                r = 0.5 * max(sx, sy)
                for _ in range(60):
                    p = np.array([bx + rng.uniform(-hx + r + 0.03, hx - r - 0.03),
                                  by + rng.uniform(-hy + r + 0.03, hy - r - 0.03)])
                    if all(np.linalg.norm(p - q) > r + 0.09 for q in placed):
                        break
                placed.append(p)
                self.set_obj(n, p[0], p[1], top + 0.001, rng.uniform(-math.pi, math.pi))

    def view(self, bench, side, dist, lateral=0.0, yaw_noise=0.0, tilt_noise=0.0, pan_noise=0.0):
        bx, by = self.lab.objects[bench]["pos"][:2]
        rx = bx + lateral
        ry = by - side * (BENCH_HALF[1] + dist)
        yaw = math.atan2(by - ry, bx - rx) + yaw_noise
        lab, m, d = self.lab, self.lab.model, self.lab.data
        adr = m.jnt_qposadr[m.joint("world_j").id]
        d.qpos[adr:adr + 3] = [rx, ry, 0.0]
        d.qpos[adr + 3:adr + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        horiz = math.hypot(bx - rx, by - ry) - 0.1
        top = SURFACE.get(bench, (BENCH_HALF, BENCH_TOP))[1]
        tilt = float(np.clip(math.atan2(1.52 - top, max(horiz, 0.3)) + tilt_noise, -0.3, 1.2))
        for j, v in (("head_0", pan_noise), ("head_1", tilt)):
            d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
        return rx, ry, yaw

    def occluder(self, on: bool, bench=None, side=1, rng=None):
        d = self.lab.data
        if not on:
            d.mocap_pos[self.occ_mocap] = [0, -3, -2]
            return
        bx, by = self.lab.objects[bench]["pos"][:2]
        off = rng.uniform(-0.45, 0.45) if rng is not None else 0.0
        (hx, hy), top = SURFACE.get(bench, (BENCH_HALF, BENCH_TOP))
        d.mocap_pos[self.occ_mocap] = [bx + off * hx / BENCH_HALF[0], by - side * (hy - 0.2), top + 0.001]
        d.mocap_quat[self.occ_mocap] = [1, 0, 0, 0] if side > 0 else [0, 0, 0, 1]

    def capture(self, seg=True):
        mujoco.mj_forward(self.lab.model, self.lab.data)
        return self.lab.rgbd(seg=seg)


def instances(lab: SmartLab, inst: np.ndarray, min_pix=MIN_PIX):
    """GT instances of target classes visible in the image."""
    out = []
    for i in np.unique(inst):
        if i <= 0:
            continue
        name = lab.obj_names[i - 1]
        cls = lab.objects[name]["cls"]
        if cls not in CLS_ID:
            continue
        mask = inst == i
        n = int(mask.sum())
        if n < min_pix:
            continue
        ys, xs = np.nonzero(mask)
        out.append({"name": name, "cls": cls, "pixels": n,
                    "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], "mask": mask})
    return out


def yolo_polygons(mask: np.ndarray, w: int, h: int):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) >= 8]
    if not cnts:
        return None
    if len(cnts) > 1:  # merge fragments (occluded objects) via the convex hull of all fragments' points
        pts = np.concatenate(cnts)
        c = cv2.convexHull(pts) if cv2.contourArea(cv2.convexHull(pts)) < 1.6 * mask.sum() else max(cnts, key=cv2.contourArea)
    else:
        c = cnts[0]
    c = c.reshape(-1, 2).astype(float)
    if len(c) < 3:
        return None
    c[:, 0] /= w
    c[:, 1] /= h
    return c.ravel().tolist()


def generate_train(out=ROOT / "datasets" / "lab_seg", n_train=1000, n_val=150, seed=0, lab=None):
    lab = lab or SmartLab(width=640, height=480)
    comp = Composer(lab)
    rng = np.random.default_rng(seed)
    for split, n in (("train", n_train), ("val", n_val)):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for k in range(n):
            comp.arrange(rng)
            bench = rng.choice(list(BENCHES))
            side = int(rng.choice(BENCHES[bench]))
            comp.view(bench, side, rng.uniform(0.45, 2.3), rng.uniform(-0.7, 0.7), rng.normal(0, 0.15),
                      rng.normal(0, 0.08), rng.normal(0, 0.15))
            lab.set_lighting(float(rng.uniform(0.12, 1.3)), ambient=False)  # train: ceiling lights only
            comp.occluder(rng.random() < 0.3, bench, side, rng)
            o = comp.capture()
            Image.fromarray(o["rgb"]).save(out / "images" / split / f"{split}_{k:05d}.jpg", quality=92)
            lines = []
            for ins in instances(lab, o["inst"]):
                poly = yolo_polygons(ins["mask"], lab.W, lab.H)
                if poly:
                    lines.append(f"{CLS_ID[ins['cls']]} " + " ".join(f"{v:.5f}" for v in poly))
            (out / "labels" / split / f"{split}_{k:05d}.txt").write_text("\n".join(lines))
    comp.occluder(False)
    lab.set_lighting(1.0)
    yaml = out / "data.yaml"
    yaml.write_text("train: images/train\nval: images/val\nnames:\n" +   # relative to this yaml (portable)
                    "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    return yaml


def generate_test(out=ROOT / "datasets" / "lab_test", lab=None, seeds=(None, 101, 202)):
    """Controlled grid: arrangement x bench(south side) x lighting x distance x occlusion."""
    lab = lab or SmartLab(width=640, height=480)
    comp = Composer(lab)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(parents=True, exist_ok=True)
    index = []
    k = 0
    for seed in seeds:
        comp.arrange(None if seed is None else np.random.default_rng(seed))
        for bench in BENCHES:
            side = BENCHES[bench][0]
            for dname, dist in DIST_LEVELS.items():
                comp.view(bench, side, dist)
                for occ in (False, True):
                    comp.occluder(occ, bench, side, None)
                    for lname, lv in LIGHT_LEVELS.items():
                        lab.set_lighting(lv)
                        o = comp.capture()
                        stem = f"test_{k:04d}"
                        Image.fromarray(o["rgb"]).save(out / "images" / f"{stem}.png")
                        K = lab.camera_intrinsics("head_rgbd")
                        pos, R = lab.camera_pose("head_rgbd")
                        objs = []
                        for ins in instances(lab, o["inst"]):
                            name = ins["name"]
                            c = lab.data.body(name).xpos.copy()
                            c[2] += 0.5 * lab.objects[name]["size"][2]
                            objs.append({k2: v for k2, v in ins.items() if k2 != "mask"} | {"center": c.tolist()})
                        np.savez_compressed(out / "gt" / f"{stem}.npz", inst=o["inst"].astype(np.int16),
                                            depth=o["depth"].astype(np.float32), K=K, cam_pos=pos, cam_R=R)
                        index.append({"stem": stem, "arrangement": "canonical" if seed is None else f"seed{seed}",
                                      "bench": bench, "distance": dname, "occlusion": "box" if occ else "none",
                                      "lighting": lname, "objects": objs})
                        k += 1
    comp.occluder(False)
    lab.set_lighting(1.0)
    (out / "index.json").write_text(json.dumps(index, indent=1))
    return out


if __name__ == "__main__":
    import sys
    import time
    t = time.time()
    lab = SmartLab(width=640, height=480)
    if "test" in sys.argv:
        generate_test(lab=lab)
    if "train" in sys.argv:
        generate_train(lab=lab)
    print("done", round(time.time() - t, 1), "s")
