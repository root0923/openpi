"""BI-SO101 policy for OpenPI π₀.₅ fine-tuning.

This module defines data transforms for the BI-SO101 dual-arm robot.
Used for both training and inference.

Data format (from LeRobot dataset):
- observation.state: 12-dim joint positions (6 for each arm) (normalized)
- observation.images.global: RGB image from global camera
- observation.images.left_handeye: RGB image from left hand-eye camera
- observation.images.right_handeye: RGB image from right hand-eye camera
- action: 12-dim joint position targets (6 for each arm) (normalized)
"""

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_bi_so101_example() -> dict:
    """Creates a random input example for the BI-SO101 dual-arm policy."""
    return {
        "observation/state": np.random.rand(12).astype(np.float32),
        "observation/images/global": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/images/left_handeye": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/images/right_handeye": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "Use both arms to grab objects and place into box",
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
class BiSO101Inputs(transforms.DataTransformFn):
    """Convert BI-SO101 dual-arm LeRobot data to model input format.

    Used for both training and inference.

    Input keys (after RepackTransform):
        - observation/images/global: global camera image
        - observation/images/left_handeye: left hand-eye camera image
        - observation/images/right_handeye: right hand-eye camera image
        - observation/state: 12-dim joint positions (6 for each arm)
        - actions: 12-dim joint position targets (training only)
        - prompt: task description
    """

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # Parse images to uint8 (H, W, C)
        if "observation/image" in data:
            # Training format after RepackTransform
            global_image = _parse_image(data["observation/image"])
            left_handeye_image = _parse_image(data["observation/left_wrist_image"])
            right_handeye_image = _parse_image(data["observation/right_wrist_image"])
            state = data["observation/state"]
        elif "images/left_wrist" in data:
            # Inference format from LeIsaac (fallback)
            global_image = _parse_image(data["images/front"])
            left_handeye_image = _parse_image(data["images/left_wrist"])
            right_handeye_image = _parse_image(data["images/right_wrist"])
            state = data["state"]
        elif "state" in data:
            # Inference format
            global_image = _parse_image(data["image"])
            left_handeye_image = _parse_image(data["left_wrist_image"])
            right_handeye_image = _parse_image(data["right_wrist_image"])
            state = data["state"]
        else:
            raise KeyError(f"Expected 'observation/image' or 'images/front' or 'image' in data, got keys: {list(data.keys())}")
        
        # Create inputs dict with fixed keys expected by the model
        inputs = {
            "state": state,
            "image": {
                "base_0_rgb": global_image,
                "left_wrist_0_rgb": left_handeye_image,
                "right_wrist_0_rgb": right_handeye_image,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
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
class BiSO101Outputs(transforms.DataTransformFn):
    """Convert model output back to BI-SO101 dual-arm format.

    Used for inference only.

    Output:
        - actions: 12-dim joint position targets (6 for each arm)
    """

    def __call__(self, data: dict) -> dict:
        # BI-SO101 has 12 joints (6 for each arm), extract first 12 dimensions
        return {"actions": np.asarray(data["actions"][:, :12])}