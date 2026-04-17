"""Realman dual-arm policy (16 DOF: left 7 joints + 1 gripper + right 7 joints + 1 gripper)."""

import dataclasses
import einops
import numpy as np
from openpi import transforms
from openpi.models import model as _model


def _parse_image(image) -> np.ndarray:
    """Parse image to uint8 (H, W, C) format."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class RealmanInputs(transforms.DataTransformFn):
    """Convert Realman dual-arm data to model input format.

    Expected input format (from convert_h5_to_lerobot.py):
    - observation/image: front camera (base_0_rgb)
    - observation/wrist_image: left wrist camera (left_wrist_0_rgb)
    - observation/chest_image: right wrist camera (right_wrist_0_rgb) [optional]
    - observation/state: 16D state [left 7 joints + 1 gripper + right 7 joints + 1 gripper]
    """

    model_type: _model.ModelType
    use_chest_image: bool = True

    def __call__(self, data: dict) -> dict:
        # Parse images - camera mapping from convert_h5_to_lerobot.py:
        # front -> base_0_rgb, wrist_left -> left_wrist_0_rgb, wrist_right -> right_wrist_0_rgb
        front_image = _parse_image(data["observation/image"])
        wrist_left_image = _parse_image(data["observation/wrist_image"])
        state = data["observation/state"]

        # Verify state dimension (16 DOF: 8 left + 8 right)
        state = np.asarray(state, dtype=np.float32)
        if state.shape[-1] != 16:
            raise ValueError(f"Expected state dimension 16 (dual-arm: 7+1 left, 7+1 right), got {state.shape[-1]}")

        image_dict = {
            "base_0_rgb": front_image,
            "left_wrist_0_rgb": wrist_left_image,
        }
        image_mask_dict = {
            "base_0_rgb": np.True_,
            "left_wrist_0_rgb": np.True_,
        }

        if self.use_chest_image:
            wrist_right_image = _parse_image(data["observation/chest_image"])
            image_dict["right_wrist_0_rgb"] = wrist_right_image
            image_mask_dict["right_wrist_0_rgb"] = np.True_
        else:
            # Pad right wrist with zeros if not using chest camera
            image_dict["right_wrist_0_rgb"] = np.zeros_like(front_image)
            # Mask padding images (False for pi0, True for pi0-FAST)
            image_mask_dict["right_wrist_0_rgb"] = (
                np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_
            )

        result = {
            "state": state,
            "image": image_dict,
            "image_mask": image_mask_dict,
            "prompt": data.get("prompt", ""),
        }

        # Only include actions if present (for training, not inference)
        if "actions" in data:
            result["actions"] = data["actions"]

        return result


@dataclasses.dataclass(frozen=True)
class RealmanOutputs(transforms.DataTransformFn):
    """Convert model output to Realman action format."""

    def __call__(self, data: dict) -> dict:
        return {"actions": data["actions"]}
