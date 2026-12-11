"""Procedural MJCF builder for the smart-lab building (lobby, corridor, Lab A, Lab B) + RB-Y1.

Building shell (floors, walls, doors, fume hood) is authored here as MJCF primitives.
Furniture / lab objects are Poly Haven CC0 meshes converted by fetch_assets.py.
The RB-Y1 model comes from MuJoCo Menagerie (Apache-2.0) and is patched only to add
cameras, sites and sensors (see patch_robot).

Outputs: environments/smart_lab.xml, environments/rby1a.xml, environments/objects.json
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
ENV_DIR = ROOT / "environments"
PH = ASSETS / "polyhaven"

WALL_H, WALL_T = 2.6, 0.15
ROBOT_START = (6.25, 1.0, math.pi / 2)  # lobby, facing north (+y)

# Room rectangles (x0, y0, x1, y1)
ROOMS = {
    "lobby": (0.0, 0.0, 12.5, 4.0),
    "corridor": (5.0, 4.0, 7.5, 10.0),
    "lab_a": (0.0, 4.0, 5.0, 10.0),
    "lab_b": (7.5, 4.0, 12.5, 10.0),
}
ROOM_NAMES_KO = {"lobby": "로비", "corridor": "복도", "lab_a": "실험실 A (소재 합성실)",
                 "lab_b": "실험실 B (소재 분석실)"}
DOORS = {  # hinge point, panel direction along y (dir), swing sign of the hinge angle, room it opens into
    # door_a is hinged at the north jamb so that the open leaf lies along y=7.6 and keeps the route to the
    # south half of Lab A (fume hood) free; door_b is hinged at the south jamb.
    "door_a": dict(hinge=(5.0, 7.6), width=1.2, sign=-1, dir=-1, room="lab_a"),
    "door_b": dict(hinge=(7.5, 6.4), width=1.2, sign=-1, dir=+1, room="lab_b"),
}


@dataclass
class Obj:
    name: str
    cls: str               # semantic class used for perception GT / prompts
    room: str
    movable: bool
    pos: list
    yaw: float = 0.0
    model: str = ""
    size: list = field(default_factory=list)  # bbox extents after placement (x, y, z)


def _quat_yaw(yaw: float) -> str:
    return f"{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"


def look_at(name: str, pos, target, fovy=60) -> str:
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    f = target - pos
    f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    xy = " ".join(f"{v:.4f}" for v in [*x, *y])
    return f'<camera name="{name}" pos="{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}" xyaxes="{xy}" fovy="{fovy}"/>'


def _part_bounds(model_id: str, part: str) -> np.ndarray:
    pts = []
    with open(PH / model_id / f"{part}.obj") as f:
        for line in f:
            if line.startswith("v "):
                pts.append([float(v) for v in line.split()[1:4]])
    p = np.asarray(pts)
    return np.stack([p.min(0), p.max(0)])


class SceneBuilder:
    def __init__(self, lighting: float = 1.0):
        self.assets: list[str] = []
        self.world: list[str] = []
        self.actuators: list[str] = []
        self.objects: list[Obj] = []
        self.loaded_meshes: set[str] = set()
        self.lighting = lighting
        self._meta_cache: dict[str, dict] = {}

    # ------------------------------------------------------------------ assets
    def meta(self, model_id: str) -> dict:
        if model_id not in self._meta_cache:
            self._meta_cache[model_id] = json.loads((PH / model_id / "meta.json").read_text())
        return self._meta_cache[model_id]

    def _ensure_part(self, model_id: str, part: dict, glass_alpha: float, scale: float = 1.0) -> tuple[str, str]:
        mesh = f"{model_id}__{part['name']}" + (f"_s{int(scale * 100)}" if scale != 1.0 else "")
        mat = f"m_{mesh}"
        if mesh not in self.loaded_meshes:
            self.loaded_meshes.add(mesh)
            self.assets.append(f'<mesh name="{mesh}" file="polyhaven/{model_id}/{part["name"]}.obj" scale="{scale} {scale} {scale}"/>')
            alpha = glass_alpha if part["glass"] else 1.0
            if part["texture"]:
                tex = f"t_{mesh}"
                self.assets.append(f'<texture name="{tex}" type="2d" file="polyhaven/{model_id}/{part["name"]}.png"/>')
                rgb = "0.85 0.95 1.0" if part["glass"] else "1 1 1"
                self.assets.append(f'<material name="{mat}" texture="{tex}" rgba="{rgb} {alpha}" '
                                   f'specular="{0.8 if part["glass"] else 0.3}" shininess="{0.9 if part["glass"] else 0.3}"/>')
            else:
                r, g, b, _ = part["rgba"]
                self.assets.append(f'<material name="{mat}" rgba="{r:.3f} {g:.3f} {b:.3f} {alpha}"/>')
        return mesh, mat

    # ------------------------------------------------------------------ objects
    def add_model(self, name: str, model_id: str, cls: str, room: str, pos, yaw=0.0,
                  movable=False, parts_filter=None, mass=0.3, glass_alpha=0.45, collide=True, scale=1.0, mocap=False):
        """Place a Poly Haven model (or a subset of its parts) with bottom-centre at pos."""
        meta = self.meta(model_id)
        parts = [p for p in meta["parts"] if parts_filter is None or parts_filter(p)]
        b = np.stack([_part_bounds(model_id, p["name"]) for p in parts]) * scale
        lo, hi = b[:, 0].min(0), b[:, 1].max(0)
        center = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        ext = hi - lo
        x, y, z = pos
        mc = ' mocap="true"' if mocap else ""
        body = [f'<body name="{name}" pos="{x:.4f} {y:.4f} {z:.4f}" quat="{_quat_yaw(yaw)}"{mc}>']
        if movable:
            body.append(f'<freejoint name="{name}_free"/>')
        off = -center
        for p in parts:
            mesh, mat = self._ensure_part(model_id, p, glass_alpha, scale)
            # graspable objects collide with the convex hull of each visual part (bottle neck, cork, ...)
            col = 'contype="1" conaffinity="1" condim="6" friction="1.5 0.05 0.01"' if movable and collide \
                else 'contype="0" conaffinity="0"'
            body.append(f'<geom type="mesh" mesh="{mesh}" material="{mat}" pos="{off[0]:.4f} {off[1]:.4f} {off[2]:.4f}" '
                        f'{col} group="0" mass="0"/>')
        if collide:
            hx, hy, hz = np.maximum(ext / 2, 0.005)
            if movable:
                # graspable objects: primitive collider + explicit mass, high friction for grasping
                if abs(hx - hy) < 0.25 * max(hx, hy):
                    body.append(f'<geom name="{name}_col" type="cylinder" size="{max(hx, hy):.4f} {hz:.4f}" '
                                f'pos="0 0 {hz:.4f}" group="4" mass="{mass}" contype="0" conaffinity="0" '
                                f'rgba="0 1 0 0.2"/>')
                else:
                    body.append(f'<geom name="{name}_col" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
                                f'pos="0 0 {hz:.4f}" group="4" mass="{mass}" contype="0" conaffinity="0" '
                                f'rgba="0 1 0 0.2"/>')
            else:
                body.append(f'<geom name="{name}_col" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
                            f'pos="0 0 {hz:.4f}" group="4" rgba="1 0 0 0.2"/>')
        body.append("</body>")
        self.world.append("\n".join(body))
        c, s = math.cos(yaw), math.sin(yaw)
        wx, wy = abs(c) * ext[0] + abs(s) * ext[1], abs(s) * ext[0] + abs(c) * ext[1]
        self.objects.append(Obj(name, cls, room, movable, [x, y, z], yaw, model_id,
                                [float(wx), float(wy), float(ext[2])]))
        return float(ext[2])

    def chem_item(self, name, prefix, cls, room, pos, yaw=0.0, mass=0.25):
        """One item from the Poly Haven chemistry_set, selected by glTF node-name prefix."""
        def flt(p):
            n = p["node"].replace("chemistry_set_", "")
            return n == prefix or n.startswith(prefix + "_")
        return self.add_model(name, "chemistry_set", cls, room, pos, yaw, movable=True,
                              parts_filter=flt, mass=mass, scale=1.6)

    # ------------------------------------------------------------------ building
    def box(self, name, center, half, material, group=0, collide=True, euler=None):
        cx, cy, cz = center
        hx, hy, hz = half
        col = "" if collide else ' contype="0" conaffinity="0"'
        rot = f' euler="{euler}"' if euler else ""
        self.world.append(f'<geom name="{name}" type="box" pos="{cx:.4f} {cy:.4f} {cz:.4f}" '
                          f'size="{hx:.4f} {hy:.4f} {hz:.4f}" material="{material}" group="{group}"{col}{rot}/>')

    def wall(self, name, p0, p1, material="wall", gaps=()):
        """Axis-aligned wall from p0 to p1 with optional door gaps [(start, end)] along the wall."""
        (x0, y0), (x1, y1) = p0, p1
        horizontal = abs(y1 - y0) < 1e-6
        a0, a1 = (x0, x1) if horizontal else (y0, y1)
        segs, cur = [], a0
        for g0, g1 in sorted(gaps):
            segs.append((cur, g0))
            cur = g1
        segs.append((cur, a1))
        for i, (s0, s1) in enumerate(segs):
            if s1 - s0 < 1e-3:
                continue
            # extend by half the wall thickness only at building corners, not at door gaps
            e0 = WALL_T / 2 if abs(s0 - a0) < 1e-6 else 0.0
            e1 = WALL_T / 2 if abs(s1 - a1) < 1e-6 else 0.0
            s0, s1 = s0 - e0, s1 + e1
            mid, half = (s0 + s1) / 2, (s1 - s0) / 2
            if horizontal:
                self.box(f"{name}_{i}", (mid, y0, WALL_H / 2), (half, WALL_T / 2, WALL_H / 2), material)
            else:
                self.box(f"{name}_{i}", (x0, mid, WALL_H / 2), (WALL_T / 2, half, WALL_H / 2), material)
        for g0, g1 in gaps:  # lintel above the door
            mid, half = (g0 + g1) / 2, (g1 - g0) / 2
            zc, zh = (2.15 + WALL_H) / 2, (WALL_H - 2.15) / 2
            if horizontal:
                self.box(f"{name}_lintel", (mid, y0, zc), (half, WALL_T / 2, zh), material)
            else:
                self.box(f"{name}_lintel", (x0, mid, zc), (WALL_T / 2, half, zh), material)

    def door(self, name, hinge, width, sign, dir_=1):
        hx, hy = hinge
        D = dir_
        lo, hi = (0, 1.75) if sign > 0 else (-1.75, 0)
        # lever handles on both faces near the free edge
        self.world.append(f"""
<body name="{name}" pos="{hx:.3f} {hy:.3f} 0">
  <joint name="{name}_hinge" type="hinge" axis="0 0 1" range="{lo} {hi}" damping="20" armature="0.5"/>
  <geom name="{name}_panel" type="box" pos="0 {D * width / 2:.3f} 1.05" size="0.025 {width / 2 - 0.01:.3f} 1.04" material="door" group="0" mass="25"/>
  <geom name="{name}_window" type="box" pos="0 {D * width / 2:.3f} 1.55" size="0.027 0.2 0.25" material="glass" group="0" contype="0" conaffinity="0" mass="0"/>
  <geom name="{name}_lever_out" type="capsule" fromto="0.06 {D * (width - 0.12):.3f} 1.0 0.06 {D * (width - 0.26):.3f} 1.0" size="0.012" material="steel" group="0" mass="0.2"/>
  <geom name="{name}_lever_in" type="capsule" fromto="-0.06 {D * (width - 0.12):.3f} 1.0 -0.06 {D * (width - 0.26):.3f} 1.0" size="0.012" material="steel" group="0" mass="0.2"/>
  <geom type="cylinder" fromto="-0.06 {D * (width - 0.12):.3f} 1.0 0.06 {D * (width - 0.12):.3f} 1.0" size="0.02" material="steel" group="0" contype="0" conaffinity="0" mass="0"/>
</body>""")
        # Scripted door opener (models an automatic door actuator; NOT robot manipulation)
        self.actuators.append(f'<position name="{name}_opener" joint="{name}_hinge" kp="400" kv="120" ctrlrange="{lo} {hi}"/>')
        self.objects.append(Obj(name, "door", DOORS[name]["room"], False, [hx, hy + D * width / 2, 0], 0.0, "mjcf", [0.05, width, 2.1]))

    def fume_hood(self, name, center, yaw, room):
        """Fume hood authored from primitives (no suitable CC0 mesh found)."""
        x, y, _ = center
        self.world.append(f"""
<body name="{name}" pos="{x:.3f} {y:.3f} 0" quat="{_quat_yaw(yaw)}">
  <geom type="box" pos="0 0 0.45" size="0.7 0.38 0.45" material="cabinet_white" group="0"/>
  <geom type="box" pos="0 0 0.92" size="0.7 0.38 0.02" material="epoxy" group="0"/>
  <geom type="box" pos="-0.68 0 1.55" size="0.02 0.38 0.62" material="cabinet_white" group="0"/>
  <geom type="box" pos="0.68 0 1.55" size="0.02 0.38 0.62" material="cabinet_white" group="0"/>
  <geom type="box" pos="0 0.36 1.55" size="0.7 0.02 0.62" material="cabinet_white" group="0"/>
  <geom type="box" pos="0 0 2.2" size="0.72 0.4 0.08" material="cabinet_white" group="0"/>
  <geom type="box" pos="0 -0.37 1.75" size="0.66 0.01 0.32" material="glass" group="0" contype="0" conaffinity="0"/>
  <geom type="box" pos="0 -0.38 1.42" size="0.66 0.015 0.02" material="steel" group="0" contype="0" conaffinity="0"/>
  <geom type="box" pos="0 -0.385 0.5" size="0.6 0.005 0.3" material="steel" group="0" contype="0" conaffinity="0"/>
  <light name="{name}_light" pos="0 0 2.05" dir="0 0 -1" diffuse="0.3 0.3 0.3" specular="0 0 0" castshadow="false"/>
</body>""")
        self.objects.append(Obj(name, "fume hood", room, False, [x, y, 0], yaw, "mjcf", [1.44, 0.8, 2.28]))
        return 0.94  # work surface height

    # ------------------------------------------------------------------ populate
    def build_building(self):
        A = self.assets
        tex = [("floor_lobby", "white_marble_floor.png", 4), ("floor_corridor", "light-gray-floor-tile.png", 6),
               ("floor_lab_a", "grigia_caldera_porcelain_floor.png", 8), ("floor_lab_b", "grigia_caldera_porcelain_floor.png", 8),
               ("wall_tex", "smooth_light_gray_plaster.png", 1), ("wall_lab_tex", "white_wall.png", 1),
               ("wood_tex", "seamless_wood_planks_floor.png", 1)]
        for name, f, _ in tex:
            A.append(f'<texture name="{name}" type="2d" file="textures/{f}"/>')
        A += [
            '<texture name="sky" type="skybox" builtin="gradient" rgb1="0.92 0.93 0.95" rgb2="0.75 0.77 0.8" width="256" height="256"/>',
            '<material name="floor_lobby" texture="floor_lobby" texrepeat="1.5 1.5" texuniform="true" reflectance="0.15"/>',
            '<material name="floor_corridor" texture="floor_corridor" texrepeat="1.2 1.2" texuniform="true" reflectance="0.05"/>',
            '<material name="floor_lab_a" texture="floor_lab_a" texrepeat="1 1" texuniform="true" rgba="0.85 0.9 0.95 1"/>',
            '<material name="floor_lab_b" texture="floor_lab_b" texrepeat="1 1" texuniform="true" rgba="1 0.96 0.9 1"/>',
            '<material name="wall" texture="wall_tex" texrepeat="2 2" texuniform="true" rgba="0.95 0.95 0.95 1"/>',
            '<material name="wall_lab" texture="wall_lab_tex" texrepeat="2 2" texuniform="true"/>',
            '<material name="door" texture="wood_tex" texrepeat="1 1" rgba="0.75 0.6 0.45 1"/>',
            '<material name="glass" rgba="0.75 0.85 0.9 0.25" specular="0.9" shininess="0.9"/>',
            '<material name="steel" rgba="0.7 0.72 0.75 1" specular="0.9" shininess="0.8"/>',
            '<material name="cabinet_white" rgba="0.92 0.93 0.94 1" specular="0.3"/>',
            '<material name="epoxy" rgba="0.15 0.16 0.18 1" specular="0.5"/>',
            '<material name="charge_pad" rgba="0.15 0.55 0.85 1"/>',
            '<material name="sign_a" rgba="0.2 0.45 0.75 1"/>',
            '<material name="sign_b" rgba="0.85 0.55 0.2 1"/>',
        ]
        # floors (top surface at z=0)
        for room, (x0, y0, x1, y1) in ROOMS.items():
            self.box(f"floor_{room}", ((x0 + x1) / 2, (y0 + y1) / 2, -0.01), ((x1 - x0) / 2, (y1 - y0) / 2, 0.01),
                     f"floor_{room}")
        # outer walls
        self.wall("wall_s", (0, 0), (12.5, 0))
        self.wall("wall_n", (0, 10), (12.5, 10))
        self.wall("wall_w", (0, 0), (0, 10))
        self.wall("wall_e", (12.5, 0), (12.5, 10))
        # lab / lobby partition (corridor open to lobby)
        self.wall("wall_lab_a_s", (0, 4), (5, 4), "wall_lab")
        self.wall("wall_lab_b_s", (7.5, 4), (12.5, 4), "wall_lab")
        # corridor walls with doors
        for name, d in DOORS.items():
            hx, hy = d["hinge"]
            g0, g1 = sorted((hy, hy + d["dir"] * d["width"]))
            self.wall(f"wall_{name}", (hx, 4), (hx, 10), "wall_lab", gaps=[(g0, g1)])
            self.door(name, (hx, hy), d["width"], d["sign"], d["dir"])
        # room signs next to doors (colour plates on corridor side)
        self.box("sign_lab_a", (5.085, 7.95, 1.6), (0.01, 0.2, 0.1), "sign_a", collide=False)
        self.box("sign_lab_b", (7.415, 7.95, 1.6), (0.01, 0.2, 0.1), "sign_b", collide=False)
        # robot charging pad in lobby
        self.box("charge_pad", (11.3, 0.9, 0.002), (0.5, 0.5, 0.002), "charge_pad", collide=False)
        # ceiling lights (scaled by self.lighting)
        L = self.lighting
        lights = {"lobby": [(3, 2), (9.5, 2)], "corridor": [(6.25, 5.5), (6.25, 8.5)],
                  "lab_a": [(1.6, 6.0), (3.4, 8.3)], "lab_b": [(9.1, 6.0), (10.9, 8.3)]}
        for room, pts in lights.items():
            for i, (lx, ly) in enumerate(pts):
                shadow = "true" if i == 0 and room.startswith("lab") else "false"
                self.world.append(f'<light name="light_{room}_{i}" pos="{lx} {ly} 2.55" dir="0 0 -1" '
                                  f'diffuse="{0.6 * L:.3f} {0.6 * L:.3f} {0.57 * L:.3f}" specular="0.1 0.1 0.1" '
                                  f'attenuation="1 0.05 0.02" cutoff="80" exponent="1" castshadow="{shadow}"/>')
        # overview / documentation cameras
        self.world += [
            '<camera name="top" pos="6.25 5.0 17.5" xyaxes="1 0 0 0 1 0" fovy="42"/>',
            '<camera name="persp_overview" pos="6.25 -5.5 11" xyaxes="1 0 0 0 0.85 0.53" fovy="55"/>',
            look_at("persp_lab_a", (4.7, 5.5, 2.4), (1.5, 8.6, 0.5), 75),
            look_at("persp_lab_b", (7.9, 4.5, 2.4), (10.6, 8.2, 0.6), 75),
            look_at("persp_lobby", (0.4, 0.4, 2.4), (8.0, 3.0, 0.2), 75),
            look_at("bench_a_close", (2.5, 8.2, 1.55), (2.5, 9.4, 0.85), 60),
            look_at("island_a_close", (2.2, 5.2, 1.5), (2.2, 6.4, 0.85), 60),
            look_at("bench_b_close", (10.0, 8.2, 1.55), (10.0, 9.4, 0.85), 60),
        ]

    def populate(self):
        # ---------------- Lab A: materials synthesis
        top = self.add_model("bench_a1", "metal_office_desk", "lab bench", "lab_a", (2.5, 9.45, 0), 0.0)
        top_i = self.add_model("bench_a2", "metal_office_desk", "lab bench", "lab_a", (2.2, 6.4, 0), 0.0)
        self.add_model("cabinet_a", "drawer_cabinet", "storage cabinet", "lab_a", (0.33, 7.6, 0), math.pi / 2)
        self.add_model("shelf_a", "Shelf_01", "shelf", "lab_a", (0.75, 4.25, 0), 0.0)
        self.fume_hood("fume_hood_a", (3.8, 4.5, 0), math.pi, "lab_a")   # open front faces the room (north)
        z = top
        bench = [("bottle_dark_a", "bottle_dark_a", "reagent bottle", 1.75, 9.3), ("bottle_dark_d", "bottle_dark_d", "reagent bottle", 1.9, 9.55),
                 ("bottle_clear_c", "bottle_clear_c", "reagent bottle", 2.05, 9.3), ("bottle_clear_b", "bottle_clear_b", "reagent bottle", 2.2, 9.5),
                 ("beaker_large", "beaker_large", "beaker", 2.55, 9.35), ("beaker_med", "beaker_med", "beaker", 2.8, 9.25),
                 ("test_tube_rack", "test_tube_stand_b", "test tube rack", 3.15, 9.5), ("bunsen_burner", "bunsen_burner", "bunsen burner", 3.45, 9.3)]
        for name, prefix, cls, x, y in bench:
            self.chem_item(name, prefix, cls, "lab_a", (x, y, z))
        self.add_model("bleach_bottle_a", "bleach_bottle", "plastic bottle", "lab_a", (1.62, 9.72, z), 0.3, movable=True, mass=0.4)
        # island bench: graspable targets facing the door
        zi = top_i
        island = [("bottle_dark_b", "bottle_dark_b", "reagent bottle", 1.75, 6.25), ("beaker_small", "beaker_small", "beaker", 2.05, 6.2),
                  ("bottle_clear_a", "bottle_clear_a", "reagent bottle", 2.35, 6.3), ("bottle_dark_c", "bottle_dark_c", "reagent bottle", 2.6, 6.5)]
        for name, prefix, cls, x, y in island:
            self.chem_item(name, prefix, cls, "lab_a", (x, y, zi))
        self.add_model("gallon_jug_a", "plastic_bottle_gallon", "plastic bottle", "lab_a", (2.95, 6.3, zi), 0.0, movable=True, mass=0.6)
        self.add_model("spray_bottle_a", "multi_cleaner_bottle", "spray bottle", "lab_a", (1.45, 6.5, zi), 0.0, movable=True, mass=0.3)
        self.add_model("extinguisher_a", "korean_fire_extinguisher_01", "fire extinguisher", "lab_a", (4.7, 9.7, 0), math.pi, movable=False)

        # ---------------- Lab B: materials analysis
        topb = self.add_model("bench_b1", "metal_office_desk", "lab bench", "lab_b", (10.0, 9.45, 0), 0.0)
        topb2 = self.add_model("bench_b2", "metal_office_desk", "lab bench", "lab_b", (10.3, 6.4, 0), 0.0)
        self.add_model("shelf_b", "Shelf_01", "shelf", "lab_b", (12.3, 7.6, 0), -math.pi / 2)
        self.add_model("cabinet_b", "drawer_cabinet", "storage cabinet", "lab_b", (9.0, 4.33, 0), 0.0)
        self.add_model("microscope_b1", "industrial_microscope", "microscope", "lab_b", (9.4, 9.5, topb), math.pi / 2, movable=False)
        self.add_model("microscope_b2", "vintage_microscope", "microscope", "lab_b", (9.95, 9.5, topb), 0.0, movable=False)
        self.add_model("lamp_b", "desk_lamp_arm_01", "desk lamp", "lab_b", (10.85, 9.75, topb), math.pi, movable=False)
        self.add_model("medical_box_b", "medical_box", "first aid kit", "lab_b", (10.62, 9.35, topb), math.pi, movable=True, mass=0.8)
        self.add_model("toolbox_b", "metal_toolbox", "toolbox", "lab_b", (9.6, 6.4, topb2), 0.0, movable=True, mass=1.0)
        self.add_model("spray_bottle_b", "multi_cleaner_bottle", "spray bottle", "lab_b", (10.15, 6.25, topb2), 0.0, movable=True, mass=0.3)
        self.chem_item("bottle_clear_d", "bottle_clear_d", "reagent bottle", "lab_b", (10.45, 6.3, topb2))
        self.chem_item("bottle_dark_e", "bottle_dark_e", "reagent bottle", "lab_b", (10.7, 6.5, topb2))
        self.add_model("bleach_bottle_b", "bleach_bottle", "plastic bottle", "lab_b", (11.0, 6.3, topb2), 1.2, movable=True, mass=0.4)
        self.add_model("crate_b", "plastic_crate_02", "plastic crate", "lab_b", (11.8, 4.5, 0), 0.0)
        self.add_model("box_b", "cardboard_box_01", "cardboard box", "lab_b", (11.8, 5.35, 0), 0.0)

        # ---------------- Corridor
        self.add_model("extinguisher_c", "korean_fire_extinguisher_01", "fire extinguisher", "corridor", (5.25, 9.6, 0), 0.0)
        self.add_model("wet_sign_c", "WetFloorSign_01", "wet floor sign", "corridor", (7.2, 9.7, 0), -0.4)

        # ---------------- Lobby
        self.add_model("sofa", "Sofa_01", "sofa", "lobby", (0.45, 1.9, 0), -math.pi / 2)
        self.add_model("coffee_table", "CoffeeTable_01", "table", "lobby", (1.75, 1.9, 0), math.pi / 2)
        self.add_model("plant", "potted_plant_02", "potted plant", "lobby", (0.5, 3.45, 0), 0.0)
        self.add_model("reception_desk", "metal_office_desk", "desk", "lobby", (10.6, 3.0, 0), math.pi)
        self.add_model("chair", "SchoolChair_01", "chair", "lobby", (10.6, 3.6, 0), math.pi)
        self.add_model("trash_bins", "metal_trash_can", "trash can", "lobby", (3.8, 3.65, 0), math.pi)
        self.populate_extra()
        # Occluder for controlled occlusion experiments (mocap, parked under the floor by default)
        self.add_model("occluder", "cardboard_box_01", "occluder box", "none", (0.0, -3.0, -2.0), 0.0,
                       collide=False, scale=0.75, mocap=True)


    def populate_extra(self):
        """Additional furniture, lab equipment and clutter (v2 scene): more targets + distractors."""
        hood_z = 0.94
        # ---- Lab A: fume hood work surface (targets behind the sash glass)
        self.chem_item("hood_beaker", "beaker_small", "beaker", "lab_a", (3.55, 4.45, hood_z))
        self.chem_item("hood_bottle_clear", "bottle_clear_e", "reagent bottle", "lab_a", (3.85, 4.4, hood_z))
        self.chem_item("hood_tube_rack", "test_tube_stand_a", "test tube rack", "lab_a", (4.2, 4.5, hood_z))
        # ---- Lab A: main bench clutter + chair + floor crate
        top = 0.788
        self.add_model("binder_a", "binder_notebook", "binder", "lab_a", (2.95, 9.76, top), 0.0, movable=True, mass=0.3)
        self.add_model("plant_small_a", "potted_plant_04", "small plant", "lab_a", (3.55, 9.78, top), 0.0)
        self.add_model("chair_a", "SchoolChair_01", "chair", "lab_a", (1.0, 9.3, 0), -math.pi / 2)
        self.add_model("crate_a", "wooden_crate_01", "wooden crate", "lab_a", (2.3, 4.36, 0), 0.0)
        self.add_model("books_a", "book_encyclopedia_set_01", "books", "lab_a", (2.3, 4.36, 0.35), 0.0)
        # ---- Lab B: analysis bench extra targets
        self.chem_item("beaker_b1", "beaker_med", "beaker", "lab_b", (9.15, 9.2, top))
        self.chem_item("bottle_dark_b1", "bottle_dark_a", "reagent bottle", "lab_b", (9.72, 9.15, top))
        self.chem_item("bottle_clear_b1", "bottle_clear_c", "reagent bottle", "lab_b", (10.22, 9.15, top))
        # ---- Lab B: island bench tools (distractors similar to targets)
        self.add_model("wrench_b", "combination_wrench", "wrench", "lab_b", (9.7, 6.72, top), math.pi / 2, movable=True, mass=0.2)
        self.add_model("spray_paint_b", "spray_paint_bottles", "spray paint cans", "lab_b", (11.12, 6.7, top), 0.0, movable=True, mass=0.4)
        self.add_model("vice_b", "bench_vice_01", "bench vice", "lab_b", (9.6, 6.07, top), math.pi / 2)
        # ---- Lab B: computer/writing desk on the east wall, crates
        self.add_model("desk_b", "SchoolDesk_01", "desk", "lab_b", (12.12, 6.3, 0), -math.pi / 2)
        self.add_model("binder_b", "binder_notebook", "binder", "lab_b", (12.12, 6.3, 0.75), math.pi / 2, movable=True, mass=0.3)
        self.add_model("crate_b2", "plastic_crate_03", "plastic crate", "lab_b", (11.8, 4.5, 0.26), 0.0)
        self.add_model("wood_crate_b", "wooden_crate_01", "wooden crate", "lab_b", (10.6, 4.3, 0), 0.0)
        self.add_model("crate_b3", "plastic_crate_01", "plastic crate", "lab_b", (10.45, 4.3, 0.35), math.pi / 2)
        # ---- Lobby: waiting area, bookshelf, plants, cabinet
        self.add_model("sofa_2", "sofa_02", "sofa", "lobby", (2.2, 0.5, 0), 0.0)
        self.add_model("bookshelf", "wooden_bookshelf_worn", "bookshelf", "lobby", (4.0, 0.36, 0), 0.0)
        self.add_model("side_table", "side_table_01", "side table", "lobby", (0.55, 0.5, 0), 0.0)
        self.add_model("vase", "ceramic_vase_01", "vase", "lobby", (0.55, 0.5, 0.551), 0.0)
        self.add_model("books_lobby", "book_encyclopedia_set_01", "books", "lobby", (1.75, 1.6, 0.523), math.pi / 2)
        self.add_model("chair_lobby", "SchoolChair_01", "chair", "lobby", (2.8, 1.9, 0), math.pi / 2)
        self.add_model("plant_big_1", "potted_plant_01", "potted plant", "lobby", (12.1, 3.65, 0), 0.0)
        self.add_model("plant_big_2", "potted_plant_01", "potted plant", "lobby", (7.9, 3.65, 0), 1.0)
        self.add_model("cabinet_lobby", "modern_wooden_cabinet", "cabinet", "lobby", (12.09, 2.0, 0), math.pi / 2)
        self.add_model("binder_lobby", "binder_notebook", "binder", "lobby", (10.3, 3.0, 0.788), 0.3, movable=True, mass=0.3)


# ---------------------------------------------------------------------- robot
def patch_robot(start=ROBOT_START) -> str:
    src = (ASSETS / "rby1" / "rby1a_1.2.xml").read_text()
    src = re.sub(r'<compiler[^>]*/>', "", src)
    src = re.sub(r'(<mesh\b[^>]*\bfile=")([^"]+")', r'\1rby1/assets/\2', src)
    # Caster contact: the Menagerie base touches the floor with a mesh collider (no caster wheels),
    # so give those geoms low friction (priority=1 makes their friction win over the floor's).
    src = re.sub(r'<geom mesh="(a_base_\d)" class="collision"/>',
                 r'<geom mesh="\1" class="collision" priority="1" friction="0.002 0.001 0.0001"/>', src)
    # Wheel velocity servos: limit gain/torque so start-up does not make the robot jump.
    for w in ("left", "right"):
        src = src.replace(f'<velocity name="{w}_wheel_act" joint="{w}_wheel" ctrlrange="-3.14 3.14"/>',
                          f'<velocity name="{w}_wheel_act" joint="{w}_wheel" ctrlrange="-10 10" kv="150" forcerange="-60 60"/>')
    # Gravity compensation on the upper body (torso, arms, head, grippers), as on the real robot's controller.
    src = re.sub(r'<body name="((?:link_|EE_|ee_|NECK)[^"]*)"', r'<body name="\1" gravcomp="1"', src)
    x, y, yaw = start
    src = src.replace('<body name="base">',
                      f'<body name="base" pos="{x} {y} 0" quat="{_quat_yaw(yaw)}">\n'
                      '      <site name="imu" pos="0 0 0.25" size="0.01"/>\n'
                      '      <site name="lidar" pos="0 0 0.32" size="0.02" rgba="0.1 0.1 0.1 1"/>\n'
                      '      <geom name="lidar_puck" type="cylinder" pos="0.1 0 0.31" size="0.045 0.03" rgba="0.1 0.1 0.12 1" group="2" contype="0" conaffinity="0" mass="0"/>', 1)

    def after(tag_name, extra):
        nonlocal src
        m = re.search(rf'<body name="{tag_name}"[^>]*>', src)
        src = src[:m.end()] + "\n" + extra + src[m.end():]

    # Third-person chase camera rigidly attached to the base (for videos / figures only)
    chase = look_at("chase", (-2.2, -0.9, 2.1), (1.0, 0.0, 0.5), 60)
    src = src.replace('<site name="imu"', chase + '\n      <site name="imu"', 1)
    # Head RGB-D camera: looks along +x of the head link, z up
    after("link_head_2", '<camera name="head_rgbd" pos="0.09 0 0.06" xyaxes="0 -1 0 0 0 1" fovy="58"/>\n'
                         '<site name="head_cam_site" pos="0.09 0 0.06" size="0.01"/>')
    for side in ("right", "left"):
        s = side[0]
        after(f"link_{side}_arm_6",
              f'<camera name="wrist_{s}" pos="0.075 0 -0.09" xyaxes="0 -1 0 0.966 0 0.259" fovy="75"/>\n'
              f'<site name="grip_{s}" pos="0 0 -0.226" size="0.008" rgba="1 0 0 0.6"/>\n'
              f'<site name="ft_{s}" pos="0 0 -0.12" size="0.008"/>')
    sensors = """
  <sensor>
    <accelerometer name="imu_acc" site="imu"/>
    <gyro name="imu_gyro" site="imu"/>
    <framequat name="imu_quat" objtype="site" objname="imu"/>
    <force name="ft_r_force" site="ft_r"/>
    <torque name="ft_r_torque" site="ft_r"/>
    <force name="ft_l_force" site="ft_l"/>
    <torque name="ft_l_torque" site="ft_l"/>
  </sensor>
</mujoco>"""
    src = src[:src.rfind("</mujoco>")] + sensors
    return src


def build(lighting: float = 1.0, out_dir: Path = ENV_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rby1a.xml").write_text(patch_robot())
    sb = SceneBuilder(lighting)
    sb.build_building()
    sb.populate()
    assets = "\n    ".join(sb.assets)
    world = "\n".join(sb.world)
    acts = "\n    ".join(sb.actuators)
    xml = f"""<mujoco model="smart_lab_rby1">
  <compiler angle="radian" autolimits="true" eulerseq="xyz" meshdir="../assets" texturedir="../assets"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" iterations="30"/>
  <size memory="200M"/>
  <visual>
    <global offwidth="1920" offheight="1080" fovy="50"/>
    <headlight ambient="0.38 0.38 0.38" diffuse="0.2 0.2 0.2" specular="0 0 0"/>
    <quality shadowsize="4096" offsamples="8"/>
    <map znear="0.01" zfar="60" haze="0.1"/>
    <rgba haze="0.9 0.92 0.95 1"/>
  </visual>
  <include file="rby1a.xml"/>
  <asset>
    {assets}
  </asset>
  <worldbody>
{world}
  </worldbody>
  <contact>
    <exclude body1="world" body2="door_a"/>
    <exclude body1="world" body2="door_b"/>
  </contact>
  <actuator>
    {acts}
  </actuator>
</mujoco>
"""
    path = out_dir / "smart_lab.xml"
    path.write_text(xml)
    meta = {"rooms": ROOMS, "room_names_ko": ROOM_NAMES_KO, "doors": DOORS, "robot_start": ROBOT_START,
            "objects": [asdict(o) for o in sb.objects]}
    (out_dir / "objects.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    return path


if __name__ == "__main__":
    import mujoco
    p = build()
    m = mujoco.MjModel.from_xml_path(str(p))
    print(p, "nbody", m.nbody, "ngeom", m.ngeom, "nmesh", m.nmesh, "nu", m.nu, "ncam", m.ncam)
