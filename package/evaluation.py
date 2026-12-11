"""Quantitative evaluation of the perception stack on the held-out MuJoCo test grid.

Metrics
* Detection + instance segmentation (YOLOE zero-shot vs fine-tuned): AP50 (mask IoU>=0.5) per class / mAP50,
  precision & recall at conf 0.25, broken down by lighting / distance / occlusion / arrangement / class.
* SAM 2 prompted segmentation (user drag box simulated as GT box +-5% jitter): mask IoU.
* 3D localisation from RGB-D: error (cm) of the estimated object centre vs GT geometric centre
  (GT centre = object body origin (bottom centre) + half the object height).
GT comes from MuJoCo segmentation rendering and is used only here, never as a model input.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from dataset import CLASSES
from perception import localize, mask_iou

ROOT = Path(__file__).resolve().parent.parent
TEST = ROOT / "datasets" / "lab_test"
OUT = ROOT / "outputs" / "eval"
CONDS = ["lighting", "distance", "occlusion", "arrangement", "bench"]


def object_ids():
    meta = json.loads((ROOT / "environments" / "objects.json").read_text())
    return {o["name"]: i + 1 for i, o in enumerate(meta["objects"])}


def load_items(limit=None):
    index = json.loads((TEST / "index.json").read_text())
    return index[:limit] if limit else index


def load_sample(item):
    rgb = np.array(Image.open(TEST / "images" / f"{item['stem']}.png"))
    g = np.load(TEST / "gt" / f"{item['stem']}.npz")
    return rgb, g


def ap50(records: pd.DataFrame, n_gt: dict):
    """All-point interpolated AP per class from per-detection TP flags."""
    out = {}
    for c in CLASSES:
        n = n_gt.get(c, 0)
        if n == 0:
            continue
        r = records[records.cls == c].sort_values("conf", ascending=False)
        if len(r) == 0:
            out[c] = 0.0
            continue
        tp = r.tp.values.astype(float)
        ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
        rec, prec = ctp / n, ctp / np.maximum(ctp + cfp, 1e-9)
        mrec = np.concatenate([[0], rec, [1]])
        mpre = np.concatenate([[1], prec, [0]])
        mpre = np.maximum.accumulate(mpre[::-1])[::-1]
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        out[c] = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return out


def evaluate_detector(det, tag: str, items=None, iou_thr=0.5, op_conf=0.25):
    items = items or load_items()
    ids = object_ids()
    det_rows, gt_rows, lat = [], [], []
    for it in items:
        rgb, g = load_sample(it)
        inst = g["inst"]
        dets = det(rgb, conf=0.01)
        lat.append(det.last_ms)
        gts = [{"name": o["name"], "cls": o["cls"], "mask": inst == ids[o["name"]], "pixels": o["pixels"],
                "center": np.array(o["center"])} for o in it["objects"]]
        used = set()
        cond = {k: it[k] for k in CONDS}
        for d in sorted(dets, key=lambda x: -x["conf"]):
            best, bj = 0.0, -1
            for j, gt in enumerate(gts):
                if j in used or gt["cls"] != d["cls"] or d["mask"] is None:
                    continue
                iou = mask_iou(d["mask"], gt["mask"])
                if iou > best:
                    best, bj = iou, j
            tp = best >= iou_thr
            row = {"stem": it["stem"], "cls": d["cls"], "conf": d["conf"], "tp": tp, "iou": best, **cond}
            if tp:
                used.add(bj)
                row["gt"] = gts[bj]["name"]
                if d["conf"] >= op_conf:  # 3D localisation using the detector's own mask
                    loc = localize(d["mask"], g["depth"], g["K"], g["cam_pos"], g["cam_R"])
                    if loc is not None:
                        row["err3d_cm"] = 100 * float(np.linalg.norm(loc["center"] - gts[bj]["center"]))
                        row["errxy_cm"] = 100 * float(np.linalg.norm((loc["center"] - gts[bj]["center"])[:2]))
            det_rows.append(row)
        for j, gt in enumerate(gts):
            gt_rows.append({"stem": it["stem"], "cls": gt["cls"], "name": gt["name"], "pixels": gt["pixels"], **cond})
    D, G = pd.DataFrame(det_rows), pd.DataFrame(gt_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / f"det_{tag}.csv", index=False)
    G.to_csv(OUT / "gt_instances.csv", index=False)
    summary = summarize_detection(D, G, op_conf)
    summary["latency_ms"] = float(np.mean(lat[1:])) if len(lat) > 1 else float(np.mean(lat))
    (OUT / f"summary_{tag}.json").write_text(json.dumps(summary, indent=1))
    return summary, D, G


def _pr(D, G, op_conf):
    d = D[D.conf >= op_conf]
    tp = int(d.tp.sum())
    fp = int((~d.tp).sum())
    n = len(G)
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(n, 1), "tp": tp, "fp": fp, "n_gt": n}


def summarize_detection(D, G, op_conf=0.25):
    n_gt = G.cls.value_counts().to_dict()
    ap = ap50(D, n_gt)
    s = {"mAP50_mask": float(np.mean(list(ap.values()))), "AP50_per_class": ap, "overall": _pr(D, G, op_conf)}
    tps = D[(D.conf >= op_conf) & D.tp]
    s["mean_mask_iou_tp"] = float(tps.iou.mean()) if len(tps) else 0.0
    if "err3d_cm" in D:
        s["loc_err3d_cm_median"] = float(tps.err3d_cm.median())
        s["loc_errxy_cm_median"] = float(tps.errxy_cm.median())
    for c in CONDS:
        s[f"by_{c}"] = {}
        for v in G[c].unique():
            Dv, Gv = D[D[c] == v], G[G[c] == v]
            s[f"by_{c}"][v] = _pr(Dv, Gv, op_conf) | {
                "mAP50_mask": float(np.mean(list(ap50(Dv, Gv.cls.value_counts().to_dict()).values())))}
    s["by_class"] = {c: _pr(D[D.cls == c], G[G.cls == c], op_conf) | {"AP50": ap.get(c, 0.0)}
                     for c in CLASSES if c in n_gt}
    return s


def evaluate_sam(seg, items=None, jitter=0.05, seed=0):
    items = items or load_items()
    ids = object_ids()
    rng = np.random.default_rng(seed)
    rows = []
    for it in items:
        rgb, g = load_sample(it)
        inst = g["inst"]
        for o in it["objects"]:
            gt = inst == ids[o["name"]]
            x0, y0, x1, y1 = o["box"]
            w, h = x1 - x0, y1 - y0
            box = [x0 + rng.normal(0, jitter) * w, y0 + rng.normal(0, jitter) * h,
                   x1 + rng.normal(0, jitter) * w, y1 + rng.normal(0, jitter) * h]
            m = seg(rgb, box=box)
            row = {"stem": it["stem"], "name": o["name"], "cls": o["cls"], "pixels": o["pixels"],
                   "iou": mask_iou(m, gt) if m is not None else 0.0, "ms": seg.last_ms,
                   **{k: it[k] for k in CONDS}}
            loc = localize(m, g["depth"], g["K"], g["cam_pos"], g["cam_R"]) if m is not None else None
            c = np.array(o["center"])
            if loc is not None:
                row["err3d_cm"] = 100 * float(np.linalg.norm(loc["center"] - c))
                row["errxy_cm"] = 100 * float(np.linalg.norm((loc["center"] - c)[:2]))
                row["err3d_surface_cm"] = 100 * float(np.linalg.norm(loc["surface"] - c))
                cam = np.asarray(g["cam_pos"])
                row["range_m"] = float(np.linalg.norm(c - cam))
            rows.append(row)
    S = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "sam2_records.csv", index=False)
    summ = {"mean_iou": float(S.iou.mean()), "iou_ge_0.5": float((S.iou >= 0.5).mean()),
            "err3d_cm_median": float(S.err3d_cm.median()), "errxy_cm_median": float(S.errxy_cm.median()),
            "err3d_surface_cm_median": float(S.err3d_surface_cm.median()),
            "latency_ms": float(S.ms.iloc[1:].mean()), "n": int(len(S))}
    for c in CONDS + ["cls"]:
        summ[f"by_{c}"] = S.groupby(c).agg(iou=("iou", "mean"), err3d_cm=("err3d_cm", "median"),
                                           n=("iou", "size")).round(4).to_dict(orient="index")
    (OUT / "summary_sam2.json").write_text(json.dumps(summ, indent=1))
    return summ, S
