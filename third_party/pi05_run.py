"""Run an official openpi script with the G1 configs (pi05_g1, pi05_g1_lora) registered. openpi env.

Usage, from third_party/openpi:
  .venv/bin/python ../pi05_run.py compute_norm_stats --config-name pi05_g1
  .venv/bin/python ../pi05_run.py train pi05_g1_lora --exp-name g1_pick_apple [--resume | --overwrite]
The arguments after the script name are the official script's own (scripts/<name>.py).
"""
import pathlib
import runpy
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pi05_g1_config  # noqa: E402,F401  (registers the configs)

script = HERE / "openpi/scripts" / f"{sys.argv[1]}.py"
sys.path.insert(0, str(script.parent.parent))        # the scripts import each other as `scripts.<name>`
sys.argv = [str(script), *sys.argv[2:]]
runpy.run_path(str(script), run_name="__main__")
