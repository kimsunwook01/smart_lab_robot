"""Minimal writer for GR00T-flavoured LeRobot v2.1 datasets (what Isaac-GR00T fine-tuning reads).

  <root>/meta/info.json, episodes.jsonl, episodes_stats.jsonl, tasks.jsonl, modality.json
  <root>/data/chunk-000/episode_000000.parquet        observation.state, action, timestamp, frame_index,
                                                      episode_index, index, task_index (one row per frame)
  <root>/videos/chunk-000/observation.images.<cam>/episode_000000.mp4   H.264 (PyAV), one per camera

The state/action vectors are the concatenation of named groups (`layout`), which modality.json maps back to
keys such as "right_arm". The language instruction is the task string, stored as task_index
(modality.json: annotation "human.task_description" -> task_index), as in Isaac-GR00T's cube_to_bowl demo.

Opening an existing dataset appends to it, so collection can be resumed. Metadata is rewritten after every
episode. meta/episodes_stats.jsonl holds LeRobot's per-episode statistics (min/max/mean/std/count per feature,
images sampled and scaled to [0, 1]); the standard lerobot loader (used by openpi) requires it for v2.1
datasets. Isaac-GR00T ignores it and writes its own meta/stats.json (gr00t.data.stats). A dataset written
before this file existed is completed with backfill_episode_stats(root).
"""
import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CHUNK = 1000


def _feature_stats(x, image=False):
    """LeRobot compute_stats conventions. x: (T, D) or (T,) values, or (N, H, W, 3) uint8 frames."""
    x = np.asarray(x)
    if image:
        x = x[np.round(np.linspace(0, len(x) - 1, min(len(x), 100))).astype(int)]        # sample frames
        step = max(1, max(x.shape[1:3]) // 150)
        x = x[:, ::step, ::step].astype(np.float64) / 255.0
        st = {k: f(x, axis=(0, 1, 2)).reshape(3, 1, 1) for k, f in
              (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))}
    else:
        x = x.astype(np.float64).reshape(len(x), -1)
        st = {k: f(x, axis=0) for k, f in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))}
    st["count"] = np.array([len(x)])
    return {k: v.tolist() for k, v in st.items()}


def episode_stats(columns, frames):
    """columns: {parquet column: (T, ...) array}; frames: {camera: (T, H, W, 3) uint8} -> stats dict."""
    st = {k: _feature_stats(v) for k, v in columns.items()}
    st.update({f"observation.images.{cam}": _feature_stats(v, image=True) for cam, v in frames.items()})
    return st


def backfill_episode_stats(root, verbose=True):
    """Write meta/episodes_stats.jsonl for a dataset that has none (reads the parquet files and videos)."""
    import pandas as pd
    root = Path(root)
    episodes = [json.loads(ln) for ln in open(root / "meta/episodes.jsonl")]
    info = json.load(open(root / "meta/info.json"))
    cams = [k.split("observation.images.")[1] for k, v in info["features"].items() if v["dtype"] == "video"]
    out = []
    for e in episodes:
        i = e["episode_index"]
        df = pd.read_parquet(root / info["data_path"].format(episode_chunk=i // CHUNK, episode_index=i))
        cols = {c: np.stack(df[c].to_numpy()) for c in df.columns}
        frames = {}
        for cam in cams:
            path = root / info["video_path"].format(episode_chunk=i // CHUNK, episode_index=i,
                                                    video_key=f"observation.images.{cam}")
            with av.open(str(path)) as c:
                frames[cam] = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
        out.append({"episode_index": i, "stats": episode_stats(cols, frames)})
        if verbose and (i + 1) % 50 == 0:
            print(f"  episode stats {i + 1}/{len(episodes)}")
    with open(root / "meta/episodes_stats.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in out)
    return len(out)


class LeRobotWriter:
    def __init__(self, root, fps, layout, cameras, robot_type="robot"):
        """layout: {group: [joint names]} (state and action share it); cameras: {name: (H, W)}."""
        self.root, self.fps, self.layout, self.cameras, self.robot_type = Path(root), fps, layout, cameras, robot_type
        self.names = [n for g in layout.values() for n in g]
        self.episodes, self.tasks, self.ep_stats = [], {}, []
        meta = self.root / "meta"
        if (meta / "episodes.jsonl").exists():
            self.episodes = [json.loads(ln) for ln in open(meta / "episodes.jsonl")]
            if not (meta / "episodes_stats.jsonl").exists():
                backfill_episode_stats(self.root, verbose=False)
            self.ep_stats = [json.loads(ln) for ln in open(meta / "episodes_stats.jsonl")]
            assert len(self.ep_stats) == len(self.episodes), "episodes_stats.jsonl does not match episodes.jsonl"
            self.tasks = {t["task"]: t["task_index"] for t in map(json.loads, open(meta / "tasks.jsonl"))}
            info = json.load(open(meta / "info.json"))
            assert info["features"]["observation.state"]["names"] == self.names, "layout differs from the dataset"
            assert info["fps"] == fps, "fps differs from the dataset"

    @property
    def num_episodes(self):
        return len(self.episodes)

    @property
    def num_frames(self):
        return sum(e["length"] for e in self.episodes)

    def add_episode(self, frames, state, action, task):
        """frames: {camera: (T, H, W, 3) uint8}; state, action: (T, D) float32; task: instruction string."""
        T = len(state)
        assert state.shape == action.shape == (T, len(self.names)), (state.shape, action.shape)
        ep = self.num_episodes
        chunk = ep // CHUNK
        tidx = self.tasks.setdefault(task, len(self.tasks))
        start = self.num_frames
        cols = {"observation.state": state.astype(np.float32), "action": action.astype(np.float32),
                "timestamp": np.arange(T, dtype=np.float32) / self.fps,
                "frame_index": np.arange(T, dtype=np.int64), "episode_index": np.full(T, ep, np.int64),
                "index": np.arange(start, start + T, dtype=np.int64), "task_index": np.full(T, tidx, np.int64)}
        table = pa.table({k: pa.array(list(v), type=pa.list_(pa.float32())) if v.ndim == 2 else pa.array(v)
                          for k, v in cols.items()})
        path = self.root / f"data/chunk-{chunk:03d}/episode_{ep:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        for cam, video in frames.items():
            assert len(video) == T, (cam, len(video), T)
            self._write_video(self.root / f"videos/chunk-{chunk:03d}/observation.images.{cam}/episode_{ep:06d}.mp4",
                              video)
        self.episodes.append({"episode_index": ep, "tasks": [task], "length": T})
        self.ep_stats.append({"episode_index": ep, "stats": episode_stats(cols, frames)})
        self._write_meta()
        return ep

    def _write_video(self, path, frames):
        path.parent.mkdir(parents=True, exist_ok=True)
        H, W = frames.shape[1:3]
        with av.open(str(path), "w") as c:
            s = c.add_stream("libx264", rate=self.fps, options={"crf": "18", "preset": "veryfast", "g": "20"})
            s.width, s.height, s.pix_fmt = W, H, "yuv420p"
            for f in frames:
                for pkt in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
                    c.mux(pkt)
            for pkt in s.encode():
                c.mux(pkt)

    def _write_meta(self):
        meta = self.root / "meta"
        meta.mkdir(parents=True, exist_ok=True)
        D = len(self.names)
        vec = lambda: {"dtype": "float32", "shape": [D], "names": self.names}
        scalar = lambda t: {"dtype": t, "shape": [1], "names": None}
        features = {"action": vec(), "observation.state": vec()}
        for cam, (H, W) in self.cameras.items():
            features[f"observation.images.{cam}"] = {
                "dtype": "video", "shape": [H, W, 3], "names": ["height", "width", "channels"],
                "info": {"video.height": H, "video.width": W, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                         "video.is_depth_map": False, "video.fps": self.fps, "video.channels": 3,
                         "has_audio": False}}
        features.update(timestamp=scalar("float32"), frame_index=scalar("int64"), episode_index=scalar("int64"),
                        index=scalar("int64"), task_index=scalar("int64"))
        n = self.num_episodes
        info = {"codebase_version": "v2.1", "robot_type": self.robot_type, "total_episodes": n,
                "total_frames": self.num_frames, "total_tasks": len(self.tasks),
                "total_videos": n * len(self.cameras), "total_chunks": (n - 1) // CHUNK + 1 if n else 0,
                "chunks_size": CHUNK, "fps": self.fps, "splits": {"train": f"0:{n}"},
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
                "features": features}
        json.dump(info, open(meta / "info.json", "w"), indent=2)
        with open(meta / "episodes.jsonl", "w") as f:
            f.writelines(json.dumps(e) + "\n" for e in self.episodes)
        with open(meta / "episodes_stats.jsonl", "w") as f:
            f.writelines(json.dumps(e) + "\n" for e in self.ep_stats)
        with open(meta / "tasks.jsonl", "w") as f:
            f.writelines(json.dumps({"task_index": i, "task": t}) + "\n"
                         for t, i in sorted(self.tasks.items(), key=lambda kv: kv[1]))
        groups, k = {}, 0
        for g, names in self.layout.items():
            groups[g] = {"start": k, "end": k + len(names)}
            k += len(names)
        modality = {"state": groups, "action": groups,
                    "video": {cam: {"original_key": f"observation.images.{cam}"} for cam in self.cameras},
                    "annotation": {"human.task_description": {"original_key": "task_index"}}}
        json.dump(modality, open(meta / "modality.json", "w"), indent=2)
