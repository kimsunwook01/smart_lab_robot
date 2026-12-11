"""Closed-loop evaluation of the fine-tuned SmolVLA on unseen randomised layouts -> outputs/vla/smolvla_eval.json"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vla_smol as VS  # noqa: E402
from robot import SmartLab  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "runs/smolvla_rby1/checkpoints/last/pretrained_model"


def main(n=10, steps=200, seed0=1000):
    runner = VS.SmolVLARunner(CKPT)
    runner.policy.config.n_action_steps = 10      # re-plan every 1 s (chunk 50 = 5 s)
    lab = SmartLab()
    eps, frames = [], []
    for i in range(n):
        rng = np.random.default_rng(seed0 + i)
        txy = VS.setup_episode(lab, rng)

        def cb(_lab, k):
            if i == 0 and k % 10 == 0:
                h, w = VS.images(lab)
                frames.append(np.concatenate([h, w], 1))
        r = VS.run_episode(lab, runner, steps=steps, callback=cb)
        eps.append({"episode": i, "seed": seed0 + i, "target_xy": np.round(txy, 3).tolist(), **r})
        print(eps[-1], flush=True)
    train = {}
    log = ROOT / "runs/smolvla_train.log"
    if log.exists():
        txt = log.read_text(errors="ignore")
        losses = re.findall(r"step:(\S+) .*?loss:([0-9.]+)", txt)
        if losses:
            train = {"logged_points": len(losses), "first": losses[0], "last": losses[-1]}
    info = json.loads((VS.DATA / "meta/info.json").read_text())
    out = {"episodes": eps, "train": train, "demos": {"episodes": info["total_episodes"], "frames": info["total_frames"]}}
    (ROOT / "outputs/vla/smolvla_eval.json").write_text(json.dumps(out, indent=1))
    if frames:
        rows = [np.concatenate(frames[j:j + 4], 1) for j in range(0, min(len(frames), 12), 4) if len(frames[j:j + 4]) == 4]
        Image.fromarray(np.concatenate(rows, 0)).save(ROOT / "outputs/vla/smolvla_frames.png")


if __name__ == "__main__":
    main()
