"""GR00T modality config for the simulated G1 + Inspire hands (datasets written by g1_vla_test.ipynb section 11).

Pass it to Isaac-GR00T fine-tuning with --embodiment-tag NEW_EMBODIMENT --modality-config-path <this file>.
Keys match the dataset's meta/modality.json (lerobot_writer.py, layout g1_tasks.G1_LAYOUT).
"""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

ACTION_HORIZON = 16          # 16 steps at 20 Hz = 0.8 s per chunk
ARM = ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)
ABS = ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)
KEYS = ["left_arm", "right_arm", "waist", "left_hand", "right_hand"]

g1_inspire_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["ego_view"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=KEYS),
    "action": ModalityConfig(
        delta_indices=list(range(ACTION_HORIZON)),
        modality_keys=KEYS,
        # arms: change from the current joint angles; waist and hands: absolute targets
        action_configs=[ARM, ARM, ABS, ABS, ABS],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}

register_modality_config(g1_inspire_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
