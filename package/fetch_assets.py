"""Download Poly Haven (CC0) glTF models and convert them to MuJoCo-ready OBJ + PNG.

Output: assets/polyhaven/<id>/part_<k>.obj, part_<k>.png (base color) and meta.json
(bounding box, per-part material info). Run once; re-running skips finished models.
"""
from __future__ import annotations

import json
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "polyhaven_src"
OUT = ROOT / "assets" / "polyhaven"
UA = {"User-Agent": "robot-vision-course-asset-fetch/1.0"}

MODELS = [
    # lab furniture / equipment
    "metal_office_desk", "chemistry_set", "industrial_microscope", "vintage_microscope",
    "drawer_cabinet", "Shelf_01", "desk_lamp_arm_01", "metal_toolbox",
    # graspable / lab consumables
    "bleach_bottle", "multi_cleaner_bottle", "plastic_bottle_gallon", "medical_box",
    "cardboard_box_01", "plastic_crate_02",
    # corridor / lobby
    "korean_fire_extinguisher_01", "metal_trash_can", "WetFloorSign_01", "Sofa_01",
    "CoffeeTable_01", "potted_plant_02", "SchoolChair_01",
    # v2 scene: additional furniture, clutter and distractors
    "SchoolDesk_01", "WoodenChair_01", "book_encyclopedia_set_01", "binder_notebook", "plastic_crate_01",
    "plastic_crate_03", "wooden_bookshelf_worn", "potted_plant_01", "potted_plant_04", "side_table_01", "sofa_02",
    "ceramic_vase_01", "adjustable_wrench", "combination_wrench", "spray_paint_bottles", "bench_vice_01",
    "power_box_01", "industrial_wall_lamp", "modern_wooden_cabinet", "wooden_crate_01",
]


def _get(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f)


def download(model_id: str, res: str = "1k") -> Path:
    req = urllib.request.Request(f"https://api.polyhaven.com/files/{model_id}", headers=UA)
    files = json.loads(urllib.request.urlopen(req, timeout=60).read())
    entry = files["gltf"][res]["gltf"]
    folder = SRC / model_id
    main = folder / Path(entry["url"]).name
    _get(entry["url"], main)
    for rel, inc in entry.get("include", {}).items():
        _get(inc["url"], folder / rel)
    return main


def _base_color_image(material) -> Image.Image | None:
    for attr in ("baseColorTexture", "image"):
        img = getattr(material, attr, None)
        if img is not None:
            return img.convert("RGB")
    return None


def _base_color_rgba(material) -> list[float]:
    f = getattr(material, "baseColorFactor", None)
    if f is None:
        return [0.7, 0.7, 0.7, 1.0]
    f = np.asarray(f, dtype=float)
    if f.max() > 1.0:
        f = f / 255.0
    return [float(x) for x in f[:4]]


def write_obj(path: Path, vertices, faces, uv=None) -> None:
    """Minimal OBJ writer (trimesh's exporter drops UVs without an MTL file)."""
    with open(path, "w") as f:
        f.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in vertices)
        if uv is not None:
            f.writelines(f"vt {u:.6f} {v:.6f}\n" for u, v in uv)
            f.writelines(f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}\n" for a, b, c in faces)
        else:
            f.writelines(f"f {a+1} {b+1} {c+1}\n" for a, b, c in faces)


def convert(model_id: str, gltf_path: Path) -> dict:
    out = OUT / model_id
    if (out / "meta.json").exists():
        return json.loads((out / "meta.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    scene = trimesh.load(gltf_path, force="scene")
    parts, k = [], 0
    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node]
        mesh = scene.geometry[geom_name].copy()
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            continue
        mesh.apply_transform(transform)
        # glTF is Y-up; MuJoCo is Z-up
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        mat = getattr(mesh.visual, "material", None)
        img = _base_color_image(mat) if mat is not None else None
        rgba = _base_color_rgba(mat) if mat is not None else [0.7, 0.7, 0.7, 1.0]
        mat_name = (getattr(mat, "name", "") or "").lower()
        glass = any(w in (mat_name + geom_name.lower()) for w in ("glass", "liquid"))
        uv = getattr(mesh.visual, "uv", None)
        has_tex = img is not None and uv is not None and len(uv) == len(mesh.vertices)
        name = f"part_{k}"
        if has_tex:
            img.thumbnail((1024, 1024))
            img.save(out / f"{name}.png")
        write_obj(out / f"{name}.obj", mesh.vertices, mesh.faces, uv if has_tex else None)
        parts.append({"name": name, "node": str(node), "texture": has_tex, "rgba": rgba, "glass": glass,
                      "material": mat_name, "faces": int(len(mesh.faces))})
        k += 1
    allv = np.vstack([trimesh.load(out / f"{p['name']}.obj", force="mesh").vertices for p in parts])
    meta = {"id": model_id, "license": "CC0", "source": f"https://polyhaven.com/a/{model_id}",
            "bbox_min": allv.min(0).tolist(), "bbox_max": allv.max(0).tolist(), "parts": parts}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def fetch_one(model_id: str) -> str:
    try:
        meta = convert(model_id, download(model_id))
        size = np.array(meta["bbox_max"]) - np.array(meta["bbox_min"])
        return f"{model_id}: {len(meta['parts'])} parts, size {np.round(size, 3).tolist()}"
    except Exception as e:  # keep going; report failures
        return f"{model_id}: FAILED {type(e).__name__}: {e}"


def fetch_all(models=MODELS) -> None:
    with ThreadPoolExecutor(8) as ex:
        for line in ex.map(fetch_one, models):
            print(line, flush=True)


if __name__ == "__main__":
    fetch_all()
