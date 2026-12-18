"""pi0.5 LoRA fine-tuning and evaluation without a notebook (same steps as g1_pi05_test.ipynb sections 2, 5, 6).

Meant to run detached, e.g. in tmux, so it keeps going when the terminal or editor is closed:

  tmux new -d -s pi05_ft 'cd <repo> && ~/.virtualenvs/Robot_Vision/bin/python run_pi05_finetune.py 2>&1 | tee -a outputs/pi05_ft/pipeline.log'
  tmux attach -t pi05_ft        (detach again with Ctrl-b d)

Steps, each skipped when its result exists:
  1. normalization statistics                      outputs/pi05_ft/assets/pi05_g1/<dataset>/norm_stats.json
  2. LoRA fine-tuning (resumes from a checkpoint)  outputs/pi05_ft/checkpoints/pi05_g1_lora/<exp>/<step>/
  3. closed-loop evaluation on new random scenes   outputs/pi05_ft/eval/<exp>.json
     final checkpoint with each --exec-horizons value, earlier kept checkpoints with the first value only
Rendering is off-screen (EGL); the notebook's fine-tuning cell then finds the final checkpoint and skips training.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"             # headless by design
os.environ.pop("DISPLAY", None)             # EGL fails if DISPLAY points at an unusable display
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import g1_model  # noqa: E402,F401  (before mujoco)
import mujoco  # noqa: E402

import door_scene  # noqa: E402
import g1_tasks  # noqa: E402
import policy_client  # noqa: E402

OPENPI_DIR = ROOT / "third_party/openpi"
PI_PY = OPENPI_DIR / ".venv/bin/python"
PI_OUT = ROOT / "outputs/pi05_ft"
FFMPEG_LIB = Path.home() / "micromamba/envs/groot/lib"
DATASET = "g1_pick_apple"


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def pi_env(**extra):
    # PYTHONUNBUFFERED: train.py prints the loss lines to stdout, which is block-buffered when redirected
    return dict(os.environ, OPENPI_DATA_HOME=str(ROOT / "weights/openpi"), PYTHONUNBUFFERED="1",
                LD_LIBRARY_PATH=f"{FFMPEG_LIB}:{os.environ.get('LD_LIBRARY_PATH', '')}", **extra)


def checkpoints(ft_dir):
    done = [p for p in ft_dir.glob("[0-9]*") if (p / "params").exists() and (p / "_CHECKPOINT_METADATA").exists()]
    return sorted(done, key=lambda p: int(p.name))


def progress(train_log):
    txt = train_log.read_text(errors="ignore")[-20000:] if train_log.exists() else ""
    m = re.findall(r"Step (\d+): .*?loss=([0-9.]+)", txt)
    return (int(m[-1][0]), float(m[-1][1])) if m else (0, None)


def norm_stats():
    stats = PI_OUT / "assets/pi05_g1" / DATASET / "norm_stats.json"
    if stats.exists():
        log(f"norm stats exist: {stats.relative_to(ROOT)}")
        return
    log("computing norm stats ...")
    out = subprocess.run([str(PI_PY), str(ROOT / "third_party/pi05_run.py"), "compute_norm_stats",
                          "--config-name", "pi05_g1"], cwd=OPENPI_DIR, env=pi_env(), capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError("compute_norm_stats failed:\n" + out.stderr[-3000:])
    log("norm stats written")


def train(exp, steps, batch):
    ft_dir = PI_OUT / "checkpoints/pi05_g1_lora" / exp
    if (ft_dir / str(steps - 1) / "_CHECKPOINT_METADATA").exists():
        log(f"final checkpoint exists: {ft_dir.relative_to(ROOT)}/{steps - 1} -> training skipped")
        return ft_dir
    resume = bool(checkpoints(ft_dir))
    ft_dir.mkdir(parents=True, exist_ok=True)
    train_log = ft_dir.parent / f"{exp}.train.log"
    cmd = [str(PI_PY), str(ROOT / "third_party/pi05_run.py"), "train", "pi05_g1_lora", "--exp-name", exp,
           "--batch-size", str(batch), "--num-train-steps", str(steps), "--resume" if resume else "--overwrite"]
    log(("resuming from step " + checkpoints(ft_dir)[-1].name if resume else "starting training")
        + f" | batch {batch}, {steps} steps | log {train_log.relative_to(ROOT)}")
    t0, last = time.time(), -1
    with open(train_log, "a") as f:
        proc = subprocess.Popen(cmd, cwd=OPENPI_DIR, stdout=f, stderr=subprocess.STDOUT,
                                env=pi_env(PI05_G1_STEPS=str(steps), XLA_PYTHON_CLIENT_MEM_FRACTION="0.9"))
    try:
        while proc.poll() is None:
            time.sleep(30)
            step, loss = progress(train_log)
            if step // 200 != last:
                last = step // 200
                log(f"  step {step:5d}/{steps} | loss {loss} | {(time.time() - t0) / 60:5.1f} min")
    except BaseException:
        proc.terminate()
        proc.wait()
        raise
    if proc.returncode:
        raise RuntimeError(f"training failed (exit {proc.returncode}):\n" + train_log.read_text(errors="ignore")[-3000:])
    log(f"training done in {(time.time() - t0) / 60:.0f} min, final loss {progress(train_log)[1]}")
    return ft_dir


def evaluate(exp, ft_dir, horizons, n, seconds, seed):
    out_path = PI_OUT / "eval" / f"{exp}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.load(open(out_path)) if out_path.exists() else {}
    task = g1_tasks.PICK_TASKS["013_apple"]
    model = g1_model.build_g1(look="real", extras=(g1_tasks.pick_scene_setup, door_scene.add_policy_camera))
    ckpts = checkpoints(ft_dir)
    for ck in reversed(ckpts):                           # final checkpoint first
        todo = [h for h in (horizons if ck == ckpts[-1] else horizons[:1])
                if f"{ck.name}/exec{h}/n{n}/s{seconds:g}/seed{seed}" not in results]
        if not todo:
            continue
        client = policy_client.PolicyClient(
            [PI_PY, ROOT / "third_party/pi05_server.py", "--config", "pi05_g1_lora", "--checkpoint", ck],
            cwd=OPENPI_DIR, log_path=ROOT / "outputs/pi05/server.log", name="pi0.5", env=pi_env())
        policy = g1_tasks.FlatPolicy(client)
        for h in todo:
            rate, res = g1_tasks.eval_pick_policy(
                model, mujoco.MjData(model), lambda m: g1_tasks.JointPolicyRunner(policy, m, task, exec_horizon=h),
                n=n, seconds=seconds, seed=seed, verbose=False)
            key = f"{ck.name}/exec{h}/n{n}/s{seconds:g}/seed{seed}"
            results[key] = {"checkpoint": ck.name, "exec_horizon": h, "n": n, "seconds": seconds, "seed": seed,
                            "success": int(sum(res)), "rate": rate, "per_scene": [bool(r) for r in res]}
            json.dump(results, open(out_path, "w"), indent=1)
            log(f"eval checkpoint {ck.name:>5s} exec_horizon {h:2d}: {sum(res)}/{n} = {rate:.0%}  "
                + "".join("o" if r else "." for r in res))
        client.close()
    log(f"results: {out_path.relative_to(ROOT)}")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="g1_pick_apple")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--exec-horizons", type=int, nargs="+", default=[8, 4, 16])
    ap.add_argument("--eval-n", type=int, default=20)
    ap.add_argument("--eval-seconds", type=float, default=18.0)
    ap.add_argument("--eval-seed", type=int, default=1000)
    args = ap.parse_args()
    log(f"pi0.5 fine-tuning pipeline: exp {args.exp}, {args.steps} steps, batch {args.batch}")
    norm_stats()
    ft_dir = train(args.exp, args.steps, args.batch)
    evaluate(args.exp, ft_dir, args.exec_horizons, args.eval_n, args.eval_seconds, args.eval_seed)
    log("pipeline finished")


if __name__ == "__main__":
    main()
