"""G1 (29 DOF) + Inspire hand MuJoCo model and the shared viewer loop.

Same code as the setup cells of g1_vla_test.ipynb (sections 1 and 3), as a module so that other notebooks
(g1_pi05_test.ipynb) build exactly the same robot and scenes:

  build_g1(look="real"|"plain", fixed_base=True, extras=(...))   URDF -> compiled MjModel with floor and lights
  run_viewer(model, controller=..., init=..., track=...)         real-time MuJoCo viewer, 20 ms frames
  run_headless(...)                                              the same loop without a window: snapshots
  run_auto(...)                                                  run_viewer if a display is available
"""
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# MuJoCo's viewer renders through GLFW and needs an X display; VS Code / SSH kernels often have none.
# Use this user's own X display if there is one; otherwise render off-screen with EGL (no viewer window).
if not os.environ.get("MUJOCO_GL"):
    if not os.environ.get("DISPLAY"):
        own = [x for x in sorted(Path("/tmp/.X11-unix").glob("X*")) if x.stat().st_uid == os.getuid()]
        if own:
            os.environ["DISPLAY"] = ":" + own[0].name[1:]
        else:
            os.environ["MUJOCO_GL"] = "egl"
HAS_DISPLAY = bool(os.environ.get("DISPLAY")) and os.environ.get("MUJOCO_GL", "glfw") == "glfw"
import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402

ROOT = Path(__file__).resolve().parent
URDF = ROOT / "assets/g1_inspire/g1_29dof_inspire_dfx.urdf"


# Realistic look, taken from doorman-lab's Isaac overlay g1_inspire_looks.usda (make_inspire_looks.py):
# every link gets the real G1 finish -- dark anodized aluminium or silver anodized aluminium.
# MuJoCo cannot read USD/MDL materials, so the MDL colour/roughness is mapped onto MuJoCo materials.
LOOKS = {   # name: (rgba, specular, shininess)   from MDL color_1 / anodization_roughness
    "g1_dark":   ([0.105, 0.105, 0.106, 1], 0.6, 0.7),     # Aluminum_Anodized, roughness 0.3
    "g1_silver": ([0.575, 0.575, 0.575, 1], 0.35, 0.25),   # Aluminum_Anodized_Silver, roughness 0.8
}
DARK_LINKS = ("hip_pitch", "ankle", "waist_yaw", "waist_roll", "head", "logo")   # rest: silver


def link_look(body_name):
    if body_name[:2] in ("L_", "R_"):        # every Inspire hand link is dark, as on the real hand
        return "g1_dark"
    if body_name == "pelvis":
        return "g1_dark"
    return "g1_dark" if any(k in body_name for k in DARK_LINKS) else "g1_silver"


def add_ground(spec):
    """Checker floor, sky box and two lights (shared by every scene in this notebook)."""
    wb = spec.worldbody
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[.2,.3,.4], rgb2=[.1,.2,.3], width=512, height=512, mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[.8,.8,.8])
    spec.add_material(name="grid", texrepeat=[1,1], reflectance=.2).textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[.3,.5,.7], rgb2=[0,0,0], width=512, height=3072)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0,0,.05], material="grid")
    wb.add_light(pos=[0,0,3.5], dir=[0,0,-1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    wb.add_light(pos=[1.5,-1.5,2.5], dir=[-1,1,-1], diffuse=[.4,.4,.4])


def build_g1(look="real", fixed_base=True, extras=()):
    """URDF -> MuJoCo model with floor and lights.
    look="real":  realistic materials (dark anodized Inspire hands, silver/dark G1 body) -- demos, vision.
    look="plain": the URDF's own flat colours (white hands), no materials -- lightweight, everyday use.
    fixed_base=True keeps the pelvis fixed in the air (there is no balance controller yet).
    extras: functions fn(spec) that add more to the scene (e.g. door_scene.add_lever_door) before compiling."""
    assert look in ("real", "plain"), look
    spec = mujoco.MjSpec.from_file(str(URDF))
    spec.modelname = f"g1_inspire_{look}"
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST   # stable with stiff servo damping
    spec.compiler.degree = False
    add_ground(spec)
    if look == "real":
        for name, (rgba, spec_, shin) in LOOKS.items():
            spec.add_material(name=name, rgba=rgba, specular=spec_, shininess=shin, reflectance=0.0)
    for b in spec.bodies:
        if b.name == "world":
            continue
        for g in b.geoms:
            if g.contype == 0:                   # URDF <visual>
                if look == "real":
                    g.material, g.rgba = link_look(b.name), LOOKS[link_look(b.name)][0]
            else:                                # URDF <collision>: same mesh, hide it (group 3)
                g.group = 3
    pelvis = spec.body("pelvis")
    pelvis.pos = [0, 0, 0.793]
    if not fixed_base:
        pelvis.add_freejoint(name="floating_base")
    # URDF <mimic> -> joint equality constraints (MuJoCo's URDF parser ignores mimic)
    mimic = set()
    for j in ET.parse(URDF).getroot().iter("joint"):
        mm = j.find("mimic")
        if mm is not None:
            mimic.add(j.get("name"))
            spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=j.get("name"), name2=mm.get("joint"),
                              data=[float(mm.get("offset", 0)), float(mm.get("multiplier", 1)), 0, 0, 0] + [0]*6)
    # joint armature/damping: the URDF has none, and the light finger links make stiff servos unstable without it
    for j in spec.joints:
        hand = j.name[:2] in ("L_", "R_")
        j.armature, j.damping = (0.001, 0.02) if hand else (0.01, 1.0)
    # position actuators on every independent joint
    for j in spec.joints:
        if j.type != mujoco.mjtJoint.mjJNT_HINGE or j.name in mimic:
            continue
        n = j.name
        kp = 300 if any(k in n for k in ("hip", "knee", "ankle", "waist")) else 5 if n[:2] in ("L_", "R_") else 80
        a = spec.add_actuator(name=n.replace("_joint", ""), target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=kp, kv=0.05 if kp < 10 else 0.05 * kp)
        a.ctrlrange = j.range; a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
    for side in ("left", "right"):   # finger meshes overlap the palm/wrist meshes at rest: ignore those contacts
        P = side[0].upper()
        for b in spec.bodies:
            if b.name.startswith(P + "_") and b.name != f"{P}_hand_base_link":
                for base in (f"{side}_wrist_yaw_link", f"{P}_hand_base_link"):
                    spec.add_exclude(bodyname1=base, bodyname2=b.name)
    for b in spec.bodies:      # arms/hands float under gravity compensation; legs are held by the actuators
        if any(k in b.name for k in ("shoulder", "elbow", "wrist", "L_", "R_", "hand", "base_link")):
            b.gravcomp = 1.0
    for fn in extras:
        fn(spec)
    return spec.compile()


FINGERS = ["index_proximal", "middle_proximal", "ring_proximal", "pinky_proximal"]


def run_viewer(model, hand_demo=True, seconds=None, cam=((0, 0, 0.75), 2.6, 150, -15), controller=None,
               init=None, track=None):
    """Open the MuJoCo viewer on `model` and simulate in real time until the window is closed.
    cam: (lookat, distance, azimuth, elevation) of the free camera at start.
    controller: optional fn(model, data) called every frame (e.g. a scripted demo).
    init: optional fn(model, data) that sets the initial state (e.g. a standing pose).
    track: body name the camera follows (e.g. "pelvis" for a walking robot)."""
    data = mujoco.MjData(model)
    if init is not None:
        init(model, data)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = cam[0]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = cam[1:]
            if track is not None:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = model.body(track).id
        t0 = time.perf_counter()
        while viewer.is_running():
            if seconds is not None and time.perf_counter() - t0 > seconds:
                break
            step_start = time.perf_counter()
            if hand_demo:
                s = 0.5 - 0.5 * np.cos(2 * np.pi * data.time / 4.0)      # 0 -> 1 -> 0 every 4 s
                for P in ("L", "R"):
                    for f in FINGERS:
                        data.actuator(f"{P}_{f}").ctrl = 1.6 * s
                    data.actuator(f"{P}_thumb_proximal_yaw").ctrl = 1.2 * s
                    data.actuator(f"{P}_thumb_proximal_pitch").ctrl = 0.5 * s
                for side in ("left", "right"):                             # bring the hands in front of the body
                    data.actuator(f"{side}_shoulder_pitch").ctrl = -0.6
                    data.actuator(f"{side}_elbow").ctrl = 0.3
            if controller is not None:
                controller(model, data)
            with viewer.lock():
                for _ in range(10):                                         # 10 x 2 ms = 20 ms per frame
                    mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, 10 * model.opt.timestep - (time.perf_counter() - step_start)))
    print(f"viewer closed, sim time {data.time:.1f} s")
    return data


def run_headless(model, hand_demo=False, seconds=None, cam=((0, 0, 0.75), 2.6, 150, -15), controller=None,
                 init=None, track=None, n_frames=6, size=(360, 480), show=True):
    """run_viewer without a window: the same 20 ms frames (as fast as the computer allows), with `n_frames`
    snapshots from the same camera shown as a strip. seconds=None means 15 s of simulation. Returns data."""
    seconds = 15.0 if seconds is None else seconds
    data = mujoco.MjData(model)
    if init is not None:
        init(model, data)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = cam[0]
    camera.distance, camera.azimuth, camera.elevation = cam[1:]
    t0, shots, times = data.time, [], np.linspace(0, seconds, n_frames)
    with mujoco.Renderer(model, *size) as renderer:
        while data.time - t0 < seconds + 1e-9:
            if len(shots) < n_frames and data.time - t0 >= times[len(shots)] - 1e-9:
                if track is not None:
                    camera.lookat[:] = data.body(track).xpos
                renderer.update_scene(data, camera)
                shots.append((data.time - t0, renderer.render().copy()))
            if hand_demo:
                s = 0.5 - 0.5 * np.cos(2 * np.pi * data.time / 4.0)
                for P in ("L", "R"):
                    for f in FINGERS:
                        data.actuator(f"{P}_{f}").ctrl = 1.6 * s
                    data.actuator(f"{P}_thumb_proximal_yaw").ctrl = 1.2 * s
                    data.actuator(f"{P}_thumb_proximal_pitch").ctrl = 0.5 * s
            if controller is not None:
                controller(model, data)
            for _ in range(10):
                mujoco.mj_step(model, data)
    if show and shots:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(shots), figsize=(3.2 * len(shots), 2.7), squeeze=False)
        for ax, (t, im) in zip(axes[0], shots):
            ax.imshow(im)
            ax.set_title(f"t = {t:.1f} s", fontsize=9)
            ax.axis("off")
        plt.tight_layout()
        plt.show()
    print(f"headless run, sim time {data.time - t0:.1f} s")
    return data


def run_auto(model, **kw):
    """run_viewer when this process has a display, run_headless otherwise (same arguments)."""
    if HAS_DISPLAY:
        kw = {k: v for k, v in kw.items() if k not in ("n_frames", "size", "show")}
        return run_viewer(model, **kw)
    return run_headless(model, **kw)
