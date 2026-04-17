"""SO101 policy for OpenPI π₀.₅ fine-tuning.

This module defines data transforms for the SO101 single-arm robot.
Used for both training and inference.

Data format (from LeRobot dataset):
- observation.state: 6-dim joint positions (normalized)
- observation.images.front: RGB image from front camera
- observation.images.wrist: RGB image from wrist camera
- action: 6-dim joint position targets (normalized)
"""

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_so101_example() -> dict:
    """Creates a random input example for the SO101 policy."""
    return {
        "observation/state": np.random.rand(6).astype(np.float32),
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "Grab orange and place into plate",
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
class SO101Inputs(transforms.DataTransformFn):
    """Convert SO101 LeRobot data to model input format.

    Used for both training and inference.

    Input keys (after RepackTransform):
        - observation/image: front camera image
        - observation/wrist_image: wrist camera image
        - observation/state: 6-dim joint positions
        - actions: 6-dim joint position targets (training only)
        - prompt: task description
    """

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # Parse images to uint8 (H, W, C)
        if "observation/image" in data:
            # Training format from LeRobot dataset
            front_image = _parse_image(data["observation/image"])
            wrist_image = _parse_image(data["observation/wrist_image"])
            state = data["observation/state"]
        elif "images/wrist" in data:
            # Inference format from LeIsaac
            front_image = _parse_image(data["images/front"])
            wrist_image = _parse_image(data["images/wrist"])
            state = data["state"]
        else:
            raise KeyError(f"Expected 'observation/image' or 'images/front' in data, got keys: {list(data.keys())}")
        # Create inputs dict with fixed keys expected by the model
        inputs = {
            "state": state,
            "image": {
                "base_0_rgb": front_image,
                "left_wrist_0_rgb": wrist_image,
                # SO101 is single-arm, pad right wrist with zeros
                "right_wrist_0_rgb": np.zeros_like(front_image),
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
class SO101Outputs(transforms.DataTransformFn):
    """Convert model output back to SO101 format.

    Used for inference only.

    Output:
        - actions: 6-dim joint position targets
    """

    def __call__(self, data: dict) -> dict:
        # SO101 has 6 joints, extract first 6 dimensions
        return {"actions": np.asarray(data["actions"][:, :6])}
