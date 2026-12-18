"""openpi (pi0.5) configs for the simulated G1 + Inspire hands. Runs in the openpi env (third_party/openpi/.venv).

Data: LeRobot datasets written by lerobot_writer.py with the layout g1_tasks.G1_LAYOUT (same dataset as the
GR00T fine-tuning, datasets/g1_pick_apple):
  observation.images.ego_view  torso camera, 640x360     -> base_0_rgb (resized with padding to 224x224);
                                                            the two wrist-camera slots are empty (masked)
  observation.state (29)       joint angles              -> state (padded to 32)
  action (29)                  joint position targets    -> actions (padded to 32), ACTION_HORIZON steps at 20 Hz
  task                         instruction               -> prompt
The arm joints (first 14 values) are trained as changes from the current joint angles, the waist and hands as
absolute targets -- the same choice as third_party/g1_inspire_config.py for GR00T.

Importing this module registers two configs in openpi's registry, so the official scripts accept them by name:
  pi05_g1        pi0.5 with the base architecture (full weights). Used to run the *base* checkpoint as a
                 "no fine-tuning" baseline, and to compute normalization statistics.
  pi05_g1_lora   the same with LoRA adapters on the VLM and the action expert: fine-tuning that fits a 32 GB GPU
                 (openpi README: full fine-tuning > 70 GB, LoRA > 22.5 GB), and inference with the result.
Paths: datasets in <repo>/datasets (HF_LEROBOT_HOME), norm stats in <repo>/outputs/pi05_ft/assets,
checkpoints in <repo>/outputs/pi05_ft/checkpoints/<config>/<exp_name>/<step>.
"""
import dataclasses
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_LEROBOT_HOME", str(ROOT / "datasets"))      # before lerobot is imported
os.environ.setdefault("HF_HUB_OFFLINE", "1")                          # the dataset is local: no hub lookups

import einops  # noqa: E402
import numpy as np  # noqa: E402
from typing_extensions import override  # noqa: E402

import openpi.models.model as _model  # noqa: E402
import openpi.models.pi0_config as pi0_config  # noqa: E402
import openpi.training.config as _config  # noqa: E402
import openpi.training.optimizer as _optimizer  # noqa: E402
import openpi.training.weight_loaders as weight_loaders  # noqa: E402
import openpi.transforms as _transforms  # noqa: E402

STATE_DIM = 29               # left arm 7, right arm 7, waist 3, left hand 6, right hand 6
N_ARM = 14                   # leading joints trained as deltas
ACTION_HORIZON = 16          # 0.8 s at 20 Hz
DATASET = "g1_pick_apple"
BASE_CHECKPOINT = "gs://openpi-assets/checkpoints/pi05_base"
OUT_DIR = ROOT / "outputs/pi05_ft"
STATS_DIR = OUT_DIR / "assets/pi05_g1"       # scripts/compute_norm_stats.py --config-name pi05_g1 writes here


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):        # LeRobot gives float32 (C, H, W) in [0, 1]
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class G1Inputs(_transforms.DataTransformFn):
    """Dataset / simulator observation -> pi0 model inputs (training and inference)."""

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        ego = _parse_image(data["observation/image"])
        empty = np.zeros_like(ego)
        masked = np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_
        inputs = {
            "state": np.asarray(data["observation/state"], np.float32),
            "image": {"base_0_rgb": ego, "left_wrist_0_rgb": empty, "right_wrist_0_rgb": empty},
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": masked, "right_wrist_0_rgb": masked},
        }
        if "actions" in data:
            inputs["actions"] = data["actions"]
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class G1Outputs(_transforms.DataTransformFn):
    """Model actions (padded to 32) -> the 29 joint targets."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :STATE_DIM])}


@dataclasses.dataclass(frozen=True)
class G1DataConfig(_config.DataConfigFactory):
    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        repack = _transforms.Group(inputs=[_transforms.RepackTransform({
            "observation/image": "observation.images.ego_view",
            "observation/state": "observation.state",
            "actions": "action",
            "prompt": "prompt",
        })])
        data_transforms = _transforms.Group(inputs=[G1Inputs(model_type=model_config.model_type)],
                                            outputs=[G1Outputs()])
        delta_mask = _transforms.make_bool_mask(N_ARM, -(STATE_DIM - N_ARM))
        data_transforms = data_transforms.push(inputs=[_transforms.DeltaActions(delta_mask)],
                                               outputs=[_transforms.AbsoluteActions(delta_mask)])
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack,
            data_transforms=data_transforms,
            model_transforms=_config.ModelTransformFactory()(model_config),
            action_sequence_keys=("action",),
        )


STEPS = int(os.environ.get("PI05_G1_STEPS", "6000"))     # training length; the LR schedule decays over it


def make_config(lora: bool, steps: int = STEPS) -> _config.TrainConfig:
    variants = dict(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora") if lora else {}
    model = pi0_config.Pi0Config(pi05=True, action_horizon=ACTION_HORIZON, **variants)
    return _config.TrainConfig(
        name="pi05_g1_lora" if lora else "pi05_g1",
        model=model,
        # both configs read the same statistics (by default each config has its own assets directory)
        data=G1DataConfig(repo_id=DATASET, assets=_config.AssetsConfig(assets_dir=str(STATS_DIR)),
                          base_config=_config.DataConfig(prompt_from_task=True)),
        weight_loader=weight_loaders.CheckpointWeightLoader(BASE_CHECKPOINT + "/params"),
        freeze_filter=model.get_freeze_filter(),
        ema_decay=None if lora else 0.999,
        batch_size=32,
        num_train_steps=steps,
        # warm-up of 300 steps, shorter for short runs (it must stay below decay_steps)
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=min(300, max(1, steps // 10)), peak_lr=5e-5,
                                                   decay_steps=steps, decay_lr=5e-6),
        save_interval=1000,      # the last checkpoint is always kept; older ones only at multiples of keep_period
        keep_period=2000,
        num_workers=4,
        wandb_enabled=False,
        assets_base_dir=str(OUT_DIR / "assets"),
        checkpoint_base_dir=str(OUT_DIR / "checkpoints"),
    )


CONFIGS = {c.name: c for c in (make_config(lora=False), make_config(lora=True))}
_config._CONFIGS_DICT.update(CONFIGS)        # so `scripts/train.py pi05_g1_lora ...` etc. find them


def norm_stats_dir(config: _config.TrainConfig) -> pathlib.Path:
    """Directory with norm_stats.json for this config's dataset."""
    return STATS_DIR / config.data.repo_id
