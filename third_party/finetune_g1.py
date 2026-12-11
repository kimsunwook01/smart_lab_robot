"""Isaac-GR00T fine-tuning (gr00t/experiment/launch_finetune.py) on a single 32 GB GPU.

launch_finetune.py hard-codes the optimizer to "adamw_torch". With the default tuning (projector + diffusion
action head, ~1.6 B trainable parameters, fp32 master weights) the fp32 AdamW states alone are ~13 GB and the
run needs ~35 GB (Isaac-GR00T getting_started/hardware_recommendation.md: 40 GB+ minimum), so it runs out of
memory on an RTX 5090. This wrapper only swaps the optimizer for bitsandbytes' paged 8-bit AdamW (~3 GB of
states) and then runs the official script unchanged; all command-line options are launch_finetune.py's.

Usage (from third_party/Isaac-GR00T, GR00T env):
  CUDA_HOME=<env with nvcc> LD_LIBRARY_PATH=<ffmpeg libs> .venv/bin/python ../finetune_g1.py <launch_finetune args>
Environment: GR00T_OPTIM overrides the optimizer name (HuggingFace TrainingArguments.optim).
"""
import os
import runpy
import sys
from pathlib import Path

import gr00t
import gr00t.experiment.experiment as experiment

OPTIM = os.environ.get("GR00T_OPTIM", "paged_adamw_8bit")
_run = experiment.run


def run(config):
    print(f"[finetune_g1] optimizer: {config.training.optim} -> {OPTIM}", flush=True)
    config.training.optim = OPTIM
    return _run(config)


experiment.run = run          # launch_finetune.py does `from gr00t.experiment.experiment import run` when run below
script = Path(gr00t.__file__).parent / "experiment/launch_finetune.py"
sys.argv[0] = str(script)
runpy.run_path(str(script), run_name="__main__")
