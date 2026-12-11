"""Zero-shot MolmoBot-RBY1Multitask evaluation in this scene (results -> outputs/vla/molmobot_eval.json)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manipulation as M  # noqa: E402
import navigation as N  # noqa: E402
import vla  # noqa: E402
from robot import SmartLab  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "outputs" / "vla"


def main():
    rows, strips = [], []
    lab = SmartLab()
    cl = vla.MolmoBotClient("pick_pnp")
    bxy = np.array(lab.objects["bench_a2"]["pos"][:2])
    for task, tgt in [("pick up the bottle", "bottle_dark_c"), ("pick up the brown bottle", "bottle_dark_b"),
                      ("pick up the spray bottle", "spray_bottle_a")]:
        lab.reset()
        nav = N.Navigator(lab)                                  # SLAM localisation
        nav.goto(N.PLACES["lab_a"])                             # real driving (door handled)
        txy = lab.data.body(tgt).xpos[:2].copy()
        sx, sy, syaw = M.stand_pose_for(bxy, txy)
        nav.dock((sx - 0.22 + 0.228 * math.cos(syaw), sy + 0.05 + 0.228 * math.sin(syaw)), syaw)
        lab.set_head(0.0, 0.75)
        vla.ready_pose(lab)
        frames = []

        def rec(k, obs, a):
            if k % 30 == 0:
                frames.append(np.concatenate([np.array(Image.fromarray(obs["head_camera"]).resize((448, 252))),
                                              np.array(Image.fromarray(obs["wrist_camera_r"]).resize((336, 252)))], 1))
        res, log = vla.run_episode(lab, cl, task, steps=150, target_body=tgt, nav=nav, record=rec)
        rows.append({"task": task, "target": tgt, **res,
                     "mean_abs_arm_delta_rad": round(float(np.mean([r["r_arm_delta_norm"] for r in log])), 4)})
        strips.append(np.concatenate(frames[:5], 1))
        print(rows[-1], flush=True)
    cl.close()
    # door opening with a point prompt on the lever, scripted opener disabled
    lab = SmartLab()
    vla.free_door(lab, "door_a")
    lab.reset(pose=(5.85 + 0.228, 7.25, math.pi), head_tilt=0.3)
    lab.set_head(0, 0.3)
    cl = vla.MolmoBotClient("door_plus_open", port=6012)
    res, log = vla.run_door_episode(lab, cl, "door_a", steps=150)
    rows.append({"task": "open the door", "target": "door_a", **res,
                 "mean_abs_arm_delta_rad": round(float(np.mean([r["r_arm_delta_norm"] for r in log])), 4)})
    print(rows[-1], flush=True)
    cl.close()
    (OUT / "molmobot_eval.json").write_text(json.dumps(rows, indent=1))
    Image.fromarray(np.concatenate(strips, 0)).save(OUT / "molmobot_frames.png")


if __name__ == "__main__":
    main()
