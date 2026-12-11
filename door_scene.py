"""Lever door + policy camera for the supported-upper-body MuJoCo G1 (built in memory with MjSpec; no file changed).

Door: transcribed from the training spawner (pinned 2cb1cc7, gr00t/rl/isaac_utils/playground/env_rand/door.py
::spawn_door, lever branch, build_latch) with the lever task values (quest3_vr sim_arm_hand/door_core.LEVER_DOOR).
Door frame (local): x = door normal (robot on -x), y = width, z = up, origin on the floor at the panel centre line.
  panel 0.9 x 2.0 x 0.04 m, 100 kg; frame posts / top beam x in [-0.07, 0.03]; total wall height 2.7 m
  hinge: z axis at (0.02, +0.45, 0), 0..150 deg, opens away from the robot (+x)        [right-opening: lever at -y]
  lever: axle (radius 0.013, length 0.195) along x at (0, -0.35, 0.90); one capsule bar each side (length 0.125)
         x axis, 0..45 deg, positive = bar tip down (assumption: physically pushing the bar down opens)
  bolt (latch): slide on the panel, 30 mm per 45 deg of lever (equality), at the free edge z = 1.9 like training;
         it protrudes 18.1 mm past the frame face at lever 0 -> the door is held until the lever passes ~27.1 deg
  drives as capped PD (USD angular drive units assumed per degree): hinge target -10 deg, k 5.5/deg, d 50/deg,
         |tau| <= 3.5 N.m; lever target -15 deg, k 50/deg, d 0.5/deg, |tau| <= 1.5 N.m
  placement: the robot-side lever bar centre at (0.42, -0.22, 0.90) in the robot frame (stage-4 door_core
         GRIP_TARGET_WORLD) -> door root at (0.5175, 0.0675, 0); robot pelvis welded at (0, 0, 0.793), facing +x.
Camera "policy_cam": training simulator.config.cameras (resolved_config) on d435_link
  (URDF g1_29dof_inspire_dfx_named: torso_link xyz 0.0576235 0.01753 0.42987, rpy 0 0.8307767 0), offset pos
  (0, 0.035, 0), rot (0.99955, 0, 0.0299955, 0) in Isaac "world" convention (+x forward, +z up), focal 1.88 /
  vertical aperture 1.4621 -> fovy 42.52 deg, rendered 384 x 216. Assumption: the MJCF torso_link frame equals the
  URDF torso_link frame.
"""
import math
from pathlib import Path

import mujoco
import numpy as np

DOOR_T = (0.42 - (-0.195 / 2), -0.22 - (-(0.45 - 0.10) + 0.125 / 2), 0.90 - 0.90)   # (0.5175, 0.0675, 0.0)
W, H, HH, HW, AX, HL, HR = 0.9, 2.0, 0.90, 0.10, 0.195, 0.125, 0.013
HINGE_KP, HINGE_KD, HINGE_MAX, HINGE_T = 5.5 * 180 / math.pi, 50 * 180 / math.pi, 3.5, math.radians(-10)
LEVER_KP, LEVER_KD, LEVER_MAX, LEVER_T = 50 * 180 / math.pi, 0.5 * 180 / math.pi, 1.5, math.radians(-15)
STROKE, RELEASE_DEG = 0.030, 27.1
PROTRUDE = STROKE * RELEASE_DEG / 45.0
D435_POS, D435_PITCH = (0.0576235, 0.01753, 0.42987), 0.8307767239493009
CAM_OFF_POS, CAM_OFF_QUAT = (0.0, 0.035, 0.0), (0.99955, 0.0, 0.0299955, 0.0)
FOVY = math.degrees(2 * math.atan(1.4621 / 2 / 1.88))
CAM_W, CAM_H = 384, 216

# Optional door-like look (visual only, physics unchanged): robosuite textures (MIT), see ASSET_SOURCES.csv.
TEX_DIR = Path(__file__).resolve().parent / "assets/textures/door"
DOOR_LOOK = {   # material: (texture file, specular, shininess, geom name prefixes)
    "door_wood": ("light-wood.png", 0.3, 0.2, ("door_panel_geom",)),
    "door_wall": ("white-plaster.png", 0.05, 0.05, ("door_frame_",)),
    "door_metal": ("steel-brushed.png", 0.8, 0.6, ("door_axle", "door_lever_", "door_latch_bolt")),
}


def _box(body, name, pos, half, rgba, mass=None, contype=1):
    g = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=list(half), rgba=list(rgba))
    if mass is not None:
        g.mass = mass
    g.contype, g.conaffinity = contype, contype
    return g


def _apply_door_look(spec):
    """Texture the lever door: light wood panel, white plaster wall, brushed-steel lever / axle / latch."""
    # Specs parsed from URDF have compiler.strippath on (directories are dropped from file names), so an absolute
    # path does not survive: point texturedir at our folder instead when the scene has none of its own.
    if not spec.compiler.texturedir:
        spec.compiler.texturedir = str(TEX_DIR)
    use_name = Path(spec.compiler.texturedir).resolve() == TEX_DIR
    for mat, (fname, specular, shininess, prefixes) in DOOR_LOOK.items():
        spec.add_texture(name=mat, type=mujoco.mjtTexture.mjTEXTURE_CUBE,
                         file=fname if use_name else str(TEX_DIR / fname))
        spec.add_material(name=mat, specular=specular, shininess=shininess).textures[
            mujoco.mjtTextureRole.mjTEXROLE_RGB] = mat
        for g in spec.geoms:
            if g.name.startswith(prefixes):
                g.material, g.rgba = mat, [1, 1, 1, 1]          # white rgba: show the texture unmodulated


def add_lever_door(spec, textured=True):
    """textured=False keeps the original flat colours."""
    hw, wall = W / 2, 2.7
    root = spec.worldbody.add_body(name="door_root", pos=list(DOOR_T))
    frame_rgba = (0.55, 0.45, 0.35, 1)
    _box(root, "door_frame_left", (-0.02, hw + 0.25, wall / 2), (0.05, 0.25, wall / 2), frame_rgba)
    _box(root, "door_frame_right", (-0.02, -hw - 0.25, wall / 2), (0.05, 0.25, wall / 2), frame_rgba)
    _box(root, "door_frame_top", (-0.02, 0, (wall - H) / 2 + H), (0.05, hw, (wall - H) / 2), frame_rgba)
    hinge_y = hw                                           # right-opening: hinge on +y, lever on -y
    panel = root.add_body(name="door_panel", pos=[0.02, hinge_y, 0])          # body frame on the hinge axis
    panel.add_joint(name="door_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], range=[0, math.radians(150)])
    _box(panel, "door_panel_geom", (-0.02, -hinge_y, H / 2), (0.02, hw - 0.002, H / 2 - 0.002), (0.78, 0.72, 0.62, 1),
         mass=100.0)
    handle = panel.add_body(name="door_handle", pos=[-0.02, -hinge_y - (hw - HW), HH])
    handle.add_joint(name="door_lever", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[-1, 0, 0], range=[0, math.radians(45)])
    metal = (0.75, 0.75, 0.78, 1)
    ax = handle.add_geom(name="door_axle", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[HR, AX / 2, 0],
                         quat=[math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0], rgba=list(metal))
    ax.mass = 0.2
    for side, sx in (("inside", -1), ("outside", 1)):     # bars along +y from the axle (toward the panel centre)
        b = handle.add_geom(name=f"door_lever_{side}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[HR, HL / 2, 0],
                            pos=[sx * AX / 2, HL / 2, 0], quat=[math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0],
                            rgba=list(metal))
        b.mass = 0.1
    latch = panel.add_body(name="door_latch", pos=[-0.103, -hinge_y - hw, 1.9])
    latch.add_joint(name="door_latch_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], range=[0, STROKE])
    _box(latch, "door_latch_bolt", (0, 0.015 - PROTRUDE + 0.0, 0), (0.012, 0.015, 0.012), metal, mass=0.1)
    eq = spec.add_equality(name="latch_follows_lever", type=mujoco.mjtEq.mjEQ_JOINT)
    eq.name1, eq.name2 = "door_latch_slide", "door_lever"
    eq.data[0:5] = [0.0, STROKE / math.radians(45), 0.0, 0.0, 0.0]
    for name, joint, kp, kd, tgt, mx in (("door_hinge_drive", "door_hinge", HINGE_KP, HINGE_KD, HINGE_T, HINGE_MAX),
                                         ("door_lever_drive", "door_lever", LEVER_KP, LEVER_KD, LEVER_T, LEVER_MAX)):
        a = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = kp                                  # ctrl stays 0 (the harness zeroes ctrl): bias holds target
        a.biasprm[0:3] = [kp * tgt, -kp, -kd]
        a.forcelimited, a.forcerange = mujoco.mjtLimited.mjLIMITED_TRUE, [-mx, mx]
    if textured:
        _apply_door_look(spec)
    return root


def _quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def add_policy_camera(spec):
    torso = spec.body("torso_link")
    q_link = np.array([math.cos(D435_PITCH / 2), 0, math.sin(D435_PITCH / 2), 0])
    off = np.asarray(CAM_OFF_QUAT, float) / np.linalg.norm(CAM_OFF_QUAT)
    conv = np.zeros(4)                                     # MuJoCo cam (x right, y up, -z fwd) in Isaac world conv.
    mujoco.mju_mat2Quat(conv, np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float).flatten())
    q = _quat_mul(_quat_mul(q_link, off), conv)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q_link)
    pos = np.asarray(D435_POS) + R.reshape(3, 3) @ np.asarray(CAM_OFF_POS)
    torso.add_camera(name="policy_cam", pos=list(pos), quat=list(q), fovy=FOVY)
    spec.worldbody.add_camera(name="outside_view", pos=[-1.3, -1.6, 1.6], xyaxes=[0.78, -0.62, 0, 0.25, 0.32, 0.91])
