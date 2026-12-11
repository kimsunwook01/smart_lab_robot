"""Check that Isaac-GR00T can read a dataset written by lerobot_writer.py (run in the GR00T env).

Generates meta/stats.json and meta/relative_stats.json (as fine-tuning would), then loads one episode through
GR00T's own LeRobotEpisodeLoader, including video decoding with torchcodec.

Usage: LD_LIBRARY_PATH=<ffmpeg libs> .venv/bin/python check_groot_dataset.py <dataset> <modality_config.py>
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np


def main(dataset, config_path):
    spec = importlib.util.spec_from_file_location("modality_config", config_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                          # registers NEW_EMBODIMENT
    cfg = next(v for k, v in vars(mod).items() if k.endswith("_config") and isinstance(v, dict))

    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.stats import generate_rel_stats, generate_stats

    generate_stats(dataset)
    generate_rel_stats(dataset, EmbodimentTag.NEW_EMBODIMENT)
    print("stats:", sorted(p.name for p in (Path(dataset) / "meta").glob("*stats*.json")))

    loader = LeRobotEpisodeLoader(dataset, cfg)
    print("episodes:", len(loader), "| usable lengths (first 5):", list(loader.get_episode_lengths())[:5])
    df = loader[0]
    print("episode 0 columns:")
    for col in df.columns:
        v = df[col].iloc[0]
        shape = np.asarray(v).shape if not isinstance(v, str) else repr(v)
        print(f"  {col:45s} {shape}")
    print("OK")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
