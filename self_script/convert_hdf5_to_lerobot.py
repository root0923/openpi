"""
Convert ACT format HDF5 to LeRobot format for single-arm robot (8 DOF).

Usage:
    cd /home/ysy/robotics/code/openpi
    python self_script/convert_hdf5_to_lerobot.py \
        --raw_dir /home/ysy/data/teleop_data/20260331_act \
        --repo_id realman_single_arm/teleop_20260331 \
        --task "Pick and place task"
"""

import shutil
from pathlib import Path
import h5py
import numpy as np
from lerobot.common.constants import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from tqdm import tqdm
import tyro


def create_single_arm_dataset(repo_id: str, fps: int = 30) -> LeRobotDataset:
    """Create empty LeRobot dataset for 8-DOF single arm (7 joints + gripper)."""

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (8,),
            "names": ["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"],
        },
        "observation.images.front": {
            "dtype": "image",
            "shape": (3, 480, 640),
            "names": ["channels", "height", "width"],
        },
        "observation.images.wrist": {
            "dtype": "image",
            "shape": (3, 480, 640),
            "names": ["channels", "height", "width"],
        },
        "observation.images.chest": {
            "dtype": "image",
            "shape": (3, 480, 640),
            "names": ["channels", "height", "width"],
        },
        "action": {
            "dtype": "float32",
            "shape": (8,),
            "names": ["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"],
        },
    }

    output_path = HF_LEROBOT_HOME / repo_id
    if output_path.exists():
        shutil.rmtree(output_path)

    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        robot_type="realman_single_arm",
        features=features,
        use_videos=False,
        image_writer_threads=5,
        image_writer_processes=10,
    )


def convert_episode(dataset: LeRobotDataset, ep_path: Path, task: str, camera_mapping: dict):
    """Convert single ACT episode to LeRobot format."""
    with h5py.File(ep_path, "r") as f:
        qpos = np.array(f["/observations/qpos"])  # (T, 8)
        action = np.array(f["/action"])  # (T, 8)

        # Load images
        images = {}
        for lerobot_name, act_name in camera_mapping.items():
            img_path = f"/observations/images/{act_name}"
            if img_path in f:
                imgs = np.array(f[img_path])  # (T, H, W, 3)
                print(f"Loaded {act_name}: shape={imgs.shape}, dtype={imgs.dtype}")
                # Convert to (T, C, H, W) for LeRobot
                images[lerobot_name] = np.transpose(imgs, (0, 3, 1, 2)).astype(np.uint8)
            else:
                print(f"Warning: {img_path} not found in {ep_path}")

        if not images:
            raise ValueError(f"No images found in {ep_path}")

        num_frames = qpos.shape[0]
        for i in range(num_frames):
            frame = {
                "observation.state": qpos[i].astype(np.float32),
                "action": action[i].astype(np.float32),
                "task": task,
            }
            for cam_name, img_array in images.items():
                frame[f"observation.images.{cam_name}"] = img_array[i]

            dataset.add_frame(frame)

    dataset.save_episode()


def main(
    raw_dir: str,
    repo_id: str,
    task: str = "Pick and place",
    fps: int = 30,
    camera_front: str = "camera_head_image",
    camera_wrist: str = "camera_left_image",
    camera_chest: str = "camera_chest_image",
    push_to_hub: bool = False,
):
    """Convert ACT format dataset to LeRobot format."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise ValueError(f"Raw directory not found: {raw_dir}")

    hdf5_files = sorted(raw_path.glob("*episode_*.hdf5"))
    if not hdf5_files:
        raise ValueError(f"No episode_*.hdf5 files found in {raw_dir}")

    print(f"Found {len(hdf5_files)} episodes")
    print(f"Creating dataset: {repo_id}")

    dataset = create_single_arm_dataset(repo_id, fps)
    camera_mapping = {"front": camera_front, "wrist": camera_wrist, "chest": camera_chest}

    for ep_path in tqdm(hdf5_files, desc="Converting episodes"):
        convert_episode(dataset, ep_path, task, camera_mapping)

    print(f"✓ Conversion complete: {len(hdf5_files)} episodes")

    if push_to_hub:
        dataset.push_to_hub()


if __name__ == "__main__":
    tyro.cli(main)
