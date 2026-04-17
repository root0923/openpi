"""
Convert HDF5 dataset to LeRobot 1.0 format.

This script converts HDF5 datasets (e.g., from IsaacLab) to LeRobot 1.0 format.
Based on the DROID conversion example but adapted for IsaacLab-style data structure.

Usage:
uv run examples/convert_hdf5_to_lerobot_v1.py

If you want to push your dataset to the Hugging Face Hub:
uv run examples/convert_hdf5_to_lerobot_v1.py --push_to_hub
"""

import os
from pathlib import Path
import shutil

import h5py
import numpy as np
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
from tqdm import tqdm
import tyro


# Feature definition for single-arm robot
SINGLE_ARM_FEATURES = {
    "observation.images.front": {
        "dtype": "image",
        "shape": (480, 640, 3),
        "names": ["height", "width", "channel"],
    },
    "observation.images.wrist": {
        "dtype": "image",
        "shape": (480, 640, 3),
        "names": ["height", "width", "channel"],
    },
    "observation.state": {
        "dtype": "float32",
        "shape": (6,),
        "names": [
            "shoulder_pan.pos",
            "shoulder_lift.pos",
            "elbow_flex.pos",
            "wrist_flex.pos",
            "wrist_roll.pos",
            "gripper.pos",
        ],
    },
    "actions": {
        "dtype": "float32",
        "shape": (6,),
        "names": [
            "shoulder_pan.pos",
            "shoulder_lift.pos",
            "elbow_flex.pos",
            "wrist_flex.pos",
            "wrist_roll.pos",
            "gripper.pos",
        ],
    },
}

# Feature definition for bi-arm robot
BI_ARM_FEATURES = {
    "observation.images.left_wrist": {
        "dtype": "image",
        "shape": (480, 640, 3),
        "names": ["height", "width", "channel"],
    },
    "observation.images.top": {
        "dtype": "image",
        "shape": (480, 640, 3),
        "names": ["height", "width", "channel"],
    },
    "observation.images.right_wrist": {
        "dtype": "image",
        "shape": (480, 640, 3),
        "names": ["height", "width", "channel"],
    },
    "observation.state": {
        "dtype": "float32",
        "shape": (12,),
        "names": [
            "left_shoulder_pan.pos",
            "left_shoulder_lift.pos",
            "left_elbow_flex.pos",
            "left_wrist_flex.pos",
            "left_wrist_roll.pos",
            "left_gripper.pos",
            "right_shoulder_pan.pos",
            "right_shoulder_lift.pos",
            "right_elbow_flex.pos",
            "right_wrist_flex.pos",
            "right_wrist_roll.pos",
            "right_gripper.pos",
        ],
    },
    "actions": {
        "dtype": "float32",
        "shape": (12,),
        "names": [
            "left_shoulder_pan.pos",
            "left_shoulder_lift.pos",
            "left_elbow_flex.pos",
            "left_wrist_flex.pos",
            "left_wrist_roll.pos",
            "left_gripper.pos",
            "right_shoulder_pan.pos",
            "right_shoulder_lift.pos",
            "right_elbow_flex.pos",
            "right_wrist_flex.pos",
            "right_wrist_roll.pos",
            "right_gripper.pos",
        ],
    },
}

# Joint position limit ranges for normalization
# IsaacLab joint position limits (in degrees)
ISAACLAB_JOINT_POS_LIMIT_RANGE = [
    (-110.0, 110.0),
    (-100.0, 100.0),
    (-100.0, 90.0),
    (-95.0, 95.0),
    (-160.0, 160.0),
    (-10, 100.0),
]

# LeRobot joint position limits (in degrees)
LEROBOT_JOINT_POS_LIMIT_RANGE = [
    (-100, 100),
    (-100, 100),
    (-100, 100),
    (-100, 100),
    (-100, 100),
    (0, 100),
]


def preprocess_joint_pos(joint_pos: np.ndarray) -> np.ndarray:
    """
    Normalize joint positions from IsaacLab range to LeRobot range.

    Args:
        joint_pos: Joint positions in radians, shape (n_frames, 6)

    Returns:
        Normalized joint positions in degrees, shape (n_frames, 6)
    """
    # Convert from radians to degrees
    joint_pos = joint_pos / np.pi * 180

    # Normalize each joint from IsaacLab range to LeRobot range
    for i in range(6):
        isaaclab_min, isaaclab_max = ISAACLAB_JOINT_POS_LIMIT_RANGE[i]
        lerobot_min, lerobot_max = LEROBOT_JOINT_POS_LIMIT_RANGE[i]
        isaac_range = isaaclab_max - isaaclab_min
        lerobot_range = lerobot_max - lerobot_min
        joint_pos[:, i] = (joint_pos[:, i] - isaaclab_min) / isaac_range * lerobot_range + lerobot_min

    return joint_pos


def process_single_arm_episode(
    dataset: LeRobotDataset,
    task: str,
    demo_group: h5py.Group,
    demo_name: str,
    skip_first_n_frames: int = 5,
) -> bool:
    """
    Process a single-arm episode and add frames to the dataset.

    Args:
        dataset: LeRobotDataset instance
        task: Task description string
        demo_group: HDF5 group containing the demo data
        demo_name: Name of the demo
        skip_first_n_frames: Number of initial frames to skip

    Returns:
        True if episode was processed successfully, False otherwise
    """
    try:
        actions = np.array(demo_group["obs/joint_pos_target"])
        joint_pos = np.array(demo_group["obs/joint_pos"])
        front_images = np.array(demo_group["obs/front"])
        wrist_images = np.array(demo_group["obs/wrist"])
    except KeyError as e:
        print(f"Demo {demo_name} is missing key {e}, skip it")
        return False

    if actions.shape[0] < 10:
        print(f"Demo {demo_name} has less than 10 frames, skip it")
        return False

    # Preprocess actions and joint positions
    actions = preprocess_joint_pos(actions)
    joint_pos = preprocess_joint_pos(joint_pos)

    # Verify all arrays have the same length
    assert actions.shape[0] == joint_pos.shape[0] == front_images.shape[0] == wrist_images.shape[0]
    total_frames = actions.shape[0]

    # Add frames to dataset (skip the first N frames)
    for frame_index in range(skip_first_n_frames, total_frames):
        frame = {
            "actions": actions[frame_index].astype(np.float32),
            "observation.state": joint_pos[frame_index].astype(np.float32),
            "observation.images.front": front_images[frame_index],
            "observation.images.wrist": wrist_images[frame_index],
            "task": task,
        }
        dataset.add_frame(frame)

    return True


def process_bi_arm_episode(
    dataset: LeRobotDataset,
    task: str,
    demo_group: h5py.Group,
    demo_name: str,
    skip_first_n_frames: int = 5,
) -> bool:
    """
    Process a bi-arm episode and add frames to the dataset.

    Args:
        dataset: LeRobotDataset instance
        task: Task description string
        demo_group: HDF5 group containing the demo data
        demo_name: Name of the demo
        skip_first_n_frames: Number of initial frames to skip

    Returns:
        True if episode was processed successfully, False otherwise
    """
    try:
        actions = np.array(demo_group["actions"])
        left_joint_pos = np.array(demo_group["obs/left_joint_pos"])
        right_joint_pos = np.array(demo_group["obs/right_joint_pos"])
        left_images = np.array(demo_group["obs/left_wrist"])
        right_images = np.array(demo_group["obs/right_wrist"])
        top_images = np.array(demo_group["obs/top"])
    except KeyError as e:
        print(f"Demo {demo_name} is missing key {e}, skip it")
        return False

    if actions.shape[0] < 10:
        print(f"Demo {demo_name} has less than 10 frames, skip it")
        return False

    # Preprocess actions and joint positions
    actions = preprocess_joint_pos(actions)
    left_joint_pos = preprocess_joint_pos(left_joint_pos)
    right_joint_pos = preprocess_joint_pos(right_joint_pos)

    # Verify all arrays have the same length
    assert (
        actions.shape[0]
        == left_joint_pos.shape[0]
        == right_joint_pos.shape[0]
        == left_images.shape[0]
        == right_images.shape[0]
        == top_images.shape[0]
    )
    total_frames = actions.shape[0]

    # Add frames to dataset (skip the first N frames)
    for frame_index in range(skip_first_n_frames, total_frames):
        frame = {
            "action": actions[frame_index].astype(np.float32),
            "observation.state": np.concatenate(
                [left_joint_pos[frame_index], right_joint_pos[frame_index]]
            ).astype(np.float32),
            "observation.images.left_wrist": left_images[frame_index],
            "observation.images.top": top_images[frame_index],
            "observation.images.right_wrist": right_images[frame_index],
            "task": task,
        }
        dataset.add_frame(frame)

    return True


def main(
    repo_id: str = "EverNorif/so101_test_orange_pick",
    robot_type: str = "so101_follower",
    fps: int = 30,
    hdf5_root: str = "/home/ysy/yzc/robots/leisaac/datasets",
    hdf5_files: list[str] | None = None,
    task: str = "Grab orange and place into plate",
    skip_first_n_frames: int = 5,
    *,
    push_to_hub: bool = False,
):
    """
    Convert HDF5 dataset to LeRobot 1.0 format.

    Args:
        repo_id: Repository ID for the output dataset (e.g., "username/dataset_name")
        robot_type: Type of robot ("so101_follower" for single-arm, "bi_so101_follower" for bi-arm)
        fps: Frames per second of the dataset
        hdf5_root: Root directory containing HDF5 files
        hdf5_files: List of HDF5 file paths (if None, will look for dataset.hdf5 in hdf5_root)
        task: Task description string
        skip_first_n_frames: Number of initial frames to skip in each episode
        push_to_hub: Whether to push the dataset to Hugging Face Hub
    """
    # Validate robot_type
    if robot_type not in ["so101_follower", "bi_so101_follower"]:
        raise ValueError("robot_type must be 'so101_follower' or 'bi_so101_follower'")

    # Set default HDF5 files if not provided
    if hdf5_files is None:
        hdf5_files = [os.path.join(hdf5_root, "1.hdf5")]

    # Clean up any existing dataset in the output directory
    output_path = HF_LEROBOT_HOME / repo_id
    if output_path.exists():
        print(f"Removing existing dataset at {output_path}")
        shutil.rmtree(output_path)

    # Create LeRobot dataset with appropriate features
    print(f"Creating LeRobot dataset: {repo_id}")
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        robot_type=robot_type,
        features=SINGLE_ARM_FEATURES if robot_type == "so101_follower" else BI_ARM_FEATURES,
        image_writer_threads=10,
        image_writer_processes=5,
    )

    # Process each HDF5 file
    total_episodes = 0
    for hdf5_id, hdf5_file in enumerate(hdf5_files):
        print(f"\n[{hdf5_id + 1}/{len(hdf5_files)}] Processing HDF5 file: {hdf5_file}")

        with h5py.File(hdf5_file, "r") as f:
            # Get all demo names
            demo_names = list(f["data"].keys())
            print(f"Found {len(demo_names)} demos: {demo_names}")

            # Process each demo
            for demo_name in tqdm(demo_names, desc="Processing demos"):
                demo_group = f["data"][demo_name]

                # Check if demo was successful (if attribute exists)
                if "success" in demo_group.attrs and not demo_group.attrs["success"]:
                    print(f"Demo {demo_name} is not successful, skip it")
                    continue

                # Process based on robot type
                if robot_type == "so101_follower":
                    valid = process_single_arm_episode(
                        dataset, task, demo_group, demo_name, skip_first_n_frames
                    )
                elif robot_type == "bi_so101_follower":
                    valid = process_bi_arm_episode(
                        dataset, task, demo_group, demo_name, skip_first_n_frames
                    )

                # Save episode if valid
                if valid:
                    dataset.save_episode()
                    total_episodes += 1
                    print(f"Saved episode {total_episodes} from demo {demo_name}")

    print(f"\nConversion complete! Total episodes saved: {total_episodes}")

    # Optionally push to Hugging Face Hub
    if push_to_hub:
        print("Pushing dataset to Hugging Face Hub...")
        dataset.push_to_hub(
            tags=[robot_type, "hdf5"],
            private=False,
            push_videos=False,  # LeRobot 1.0 uses images, not videos
            license="apache-2.0",
        )
        print(f"Dataset pushed to hub: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    tyro.cli(main)
