"""SO101 EE (End-Effector) policy for OpenPI π₀.₅ fine-tuning.

This module defines data transforms for the SO101 single-arm robot with end-effector control.
Used for both training and inference.

Data format (from LeRobot dataset):
- observation.state: 7-dim end-effector pose (x, y, z, wx, wy, wz, gripper_pos)
- observation.images.handeye: RGB image from hand-eye camera
- observation.images.global: RGB image from global camera
- action: 7-dim end-effector pose targets
"""

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_so101_ee_example() -> dict:
    """Creates a random input example for the SO101 EE policy."""
    return {
        "observation/state": np.random.rand(7).astype(np.float32),
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "Open the electrical panel door and close the door",
    }


def _parse_image(image) -> np.ndarray:
    """Parse image to uint8 (H, W, C) format."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class SO101EEInputs(transforms.DataTransformFn):
    """Convert SO101 EE LeRobot data to model input format.

    Used for both training and inference.

    Input keys (after RepackTransform):
        - observation/image: global camera image
        - observation/wrist_image: hand-eye camera image
        - observation/state: 7-dim end-effector pose (x, y, z, wx, wy, wz, gripper_pos)
        - actions: 7-dim end-effector pose targets (training only)
        - prompt: task description
    """

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # Parse images to uint8 (H, W, C)
        if "observation/image" in data:
            # Training format from LeRobot dataset
            global_image = _parse_image(data["observation/image"])
            handeye_image = _parse_image(data["observation/wrist_image"])
            state = data["observation/state"]
        elif "images/handeye" in data:
            # Inference format (if needed)
            global_image = _parse_image(data["images/global"])
            handeye_image = _parse_image(data["images/handeye"])
            state = data["state"]
        else:
            raise KeyError(f"Expected 'observation/image' or 'images/global' in data, got keys: {list(data.keys())}")

        # Create inputs dict with fixed keys expected by the model
        inputs = {
            "state": state,
            "image": {
                "base_0_rgb": global_image,
                "left_wrist_0_rgb": handeye_image,
                # SO101 is single-arm, pad right wrist with zeros
                "right_wrist_0_rgb": np.zeros_like(global_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                # Mask padding images (False for pi0, True for pi0-FAST)
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }

        # Actions are only available during training
        if "actions" in data:
            inputs["actions"] = data["actions"]

        # Pass the prompt (language instruction) to the model
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class SO101EEOutputs(transforms.DataTransformFn):
    """Convert model output back to SO101 EE format.

    Used for inference only.

    Output:
        - actions: 7-dim end-effector pose targets (x, y, z, wx, wy, wz, gripper_pos)
    """

    def __call__(self, data: dict) -> dict:
        # SO101 EE has 7 dimensions, extract first 7 dimensions
        return {"actions": np.asarray(data["actions"][:, :7])}
