#!/usr/bin/env python3
"""
OpenPI PI0.5模型在BI-SO101双臂机器人上的推理脚本（OpenPI目录）

运行说明：
1. 该脚本位于OpenPI目录下
2. 使用OpenPI的uv环境运行
3. 自动添加lerobot代码路径到PYTHONPATH

功能：
- 连接BI-SO101机器人
- 使用OpenPI训练的pi05_bi_so101模型进行推理
- 记录3个相机的图像（global, left_handeye, right_handeye）
- 支持10步动作序列执行
- 保存推理数据（图像、关节位置、动作）
- 可选实时可视化

"""

import argparse
import csv
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import imageio

# 自动添加lerobot代码路径到PYTHONPATH
LEROBOT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "lerobot"))
if LEROBOT_PATH not in sys.path:
    sys.path.insert(0, LEROBOT_PATH)
    print(f"✅ 添加Lerobot路径到PYTHONPATH: {LEROBOT_PATH}")

# 导入所需模块
try:
    from lerobot.robots.bi_so101_follower import BiSO101Follower
    from lerobot.robots.bi_so101_follower.config_bi_so101_follower import BiSO101FollowerConfig
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    print("✅ LeRobot导入成功")
except Exception as e:
    print(f"❌ LeRobot导入失败: {e}")
    print(f"当前PYTHONPATH: {sys.path}")
    sys.exit(1)

try:
    from training import config as _config
    from policies import policy_config
    print("✅ OpenPI导入成功")
except Exception as e:
    print(f"❌ OpenPI导入失败: {e}")
    print(f"当前PYTHONPATH: {sys.path}")
    sys.exit(1)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("inference.log")
    ]
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="OpenPI PI0.5 Bi-SO101 Inference")
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints/pi05_bi_so101/my_experiment",
        help="Path to OpenPI checkpoint directory"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Open the protective cover, press the button, and then close the protective cover",
        help="Task description for the policy"
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./inference_results",
        help="Directory to save inference data"
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=100,
        help="Maximum number of steps per episode"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="Control frequency (Hz)"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Visualize camera images in real-time"
    )
    parser.add_argument(
        "--save_images",
        action="store_true",
        help="Save camera images as individual files"
    )
    parser.add_argument(
        "--save_video",
        action="store_true",
        help="Save camera images as videos"
    )

    return parser.parse_args()


def create_robot_config() -> BiSO101FollowerConfig:
    """创建BI-SO101机器人配置"""
    return BiSO101FollowerConfig(
        left_arm_port="/dev/ttyACM3",
        right_arm_port="/dev/ttyACM0",
        left_arm_disable_torque_on_disconnect=True,
        right_arm_disable_torque_on_disconnect=True,
        left_arm_max_relative_target=0.1,
        right_arm_max_relative_target=0.1,
        left_arm_use_degrees=False,
        right_arm_use_degrees=False,
        cameras={
            "global": OpenCVCameraConfig(
                type="opencv",
                index_or_path=0,
                width=640,
                height=480,
                fps=30
            ),
            "left_handeye": OpenCVCameraConfig(
                type="opencv",
                index_or_path=4,
                width=640,
                height=480,
                fps=30
            ),
            "right_handeye": OpenCVCameraConfig(
                type="opencv",
                index_or_path=2,
                width=640,
                height=480,
                fps=30
            )
        }
    )


def extract_joint_positions(robot_obs: dict) -> np.ndarray:
    """从机器人观测中提取12维关节位置（左臂6个 + 右臂6个）"""
    joint_names = [
        "shoulder_pan.pos",
        "shoulder_lift.pos",
        "elbow_flex.pos",
        "wrist_flex.pos",
        "wrist_roll.pos",
        "gripper.pos"
    ]

    left_joints = []
    right_joints = []

    for name in joint_names:
        left_joints.append(robot_obs.get(f"left_{name}", 0.0))
        right_joints.append(robot_obs.get(f"right_{name}", 0.0))

    return np.array(left_joints + right_joints, dtype=np.float32)


def convert_to_robot_format(action: np.ndarray) -> dict:
    """将OpenPI输出的12维action转换为机器人可接受的格式"""
    joint_names = [
        "shoulder_pan.pos",
        "shoulder_lift.pos",
        "elbow_flex.pos",
        "wrist_flex.pos",
        "wrist_roll.pos",
        "gripper.pos"
    ]

    robot_action = {}

    # 左臂（前6个关节）
    for i, name in enumerate(joint_names):
        robot_action[f"left_{name}"] = float(action[i])

    # 右臂（后6个关节）
    for i, name in enumerate(joint_names):
        robot_action[f"right_{name}"] = float(action[i + 6])

    return robot_action


def save_inference_data(save_dir: str, episode_index: int, step: int, observation: dict, action: dict):
    """保存单步推理数据"""
    step_dir = Path(save_dir) / f"episode_{episode_index:03d}" / f"step_{step:03d}"
    step_dir.mkdir(parents=True, exist_ok=True)

    # 保存关节位置
    state = extract_joint_positions(observation)
    np.save(step_dir / "state.npy", state)

    # 保存动作
    action_arr = np.array([
        action[f"left_shoulder_pan.pos"],
        action[f"left_shoulder_lift.pos"],
        action[f"left_elbow_flex.pos"],
        action[f"left_wrist_flex.pos"],
        action[f"left_wrist_roll.pos"],
        action[f"left_gripper.pos"],
        action[f"right_shoulder_pan.pos"],
        action[f"right_shoulder_lift.pos"],
        action[f"right_elbow_flex.pos"],
        action[f"right_wrist_flex.pos"],
        action[f"right_wrist_roll.pos"],
        action[f"right_gripper.pos"],
    ], dtype=np.float32)
    np.save(step_dir / "action.npy", action_arr)

    # 保存相机图像
    for cam_name in ["global", "left_handeye", "right_handeye"]:
        if cam_name in observation:
            img = observation[cam_name]
            imageio.imwrite(step_dir / f"{cam_name}.png", img)


def main():
    args = parse_args()

    logger.info(f"=== OpenPI PI0.5 Bi-SO101 推理启动 ===")
    logger.info(f"Checkpoint: {args.checkpoint_dir}")
    logger.info(f"Prompt: {args.prompt}")

    # 创建保存目录
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. 加载OpenPI策略
    logger.info(f"Loading policy from: {args.checkpoint_dir}")
    try:
        config = _config.get_config("pi05_bi_so101")
        policy = policy_config.create_trained_policy(config, args.checkpoint_dir)
        logger.info("✅ Policy loaded successfully")
    except Exception as e:
        logger.error(f"❌ Failed to load policy: {e}")
        logger.error("Please check that you have installed openpi with 'pip install -e .'")
        import traceback
        logger.error(traceback.format_exc())
        return False

    # 2. 初始化机器人
    logger.info("Initializing BI-SO101 robot")
    try:
        robot_config = create_robot_config()
        robot = BiSO101Follower(robot_config)
        robot.connect(calibrate=True)
        logger.info("✅ Robot connected and calibrated")
    except Exception as e:
        logger.error(f"❌ Failed to initialize robot: {e}")
        return False

    # 3. 准备数据记录
    csv_file = save_dir / "inference_log.csv"
    csv_fields = [
        "step",
        "timestamp",
        "left_shoulder_pan", "left_shoulder_lift", "left_elbow_flex",
        "left_wrist_flex", "left_wrist_roll", "left_gripper",
        "right_shoulder_pan", "right_shoulder_lift", "right_elbow_flex",
        "right_wrist_flex", "right_wrist_roll", "right_gripper"
    ]

    with open(csv_file, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()

    # 4. 视频录制准备
    video_writers = {}
    if args.save_video:
        for cam_name in ["global", "left_handeye", "right_handeye"]:
            video_path = save_dir / f"{cam_name}_video.mp4"
            video_writers[cam_name] = imageio.get_writer(
                video_path,
                fps=args.fps,
                codec='libx264',
                quality=9
            )

    # 5. 控制循环
    all_frames = {}
    if args.save_video or args.save_images:
        all_frames = {
            "global": [],
            "left_handeye": [],
            "right_handeye": []
        }

    try:
        policy.reset()

        for step in range(args.max_steps):
            start_time = time.time()

            # 获取机器人观测
            observation = robot.get_observation()

            # 提取关节位置和图像
            state = extract_joint_positions(observation)
            openpi_obs = {
                "state": state,
                "image": observation["global"],
                "left_wrist_image": observation["left_handeye"],
                "right_wrist_image": observation["right_handeye"],
                "prompt": args.prompt
            }

            # 推理动作
            try:
                action_chunk = policy.infer(openpi_obs)
            except Exception as e:
                logger.error(f"❌ Policy inference failed at step {step}: {e}")
                continue

            # 执行第一个动作
            first_action = action_chunk[0]
            robot_action = convert_to_robot_format(first_action)

            # 发送动作到机器人
            try:
                sent_action = robot.send_action(robot_action)
            except Exception as e:
                logger.error(f"❌ Failed to send action at step {step}: {e}")
                continue

            # 记录数据
            with open(csv_file, mode='a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=csv_fields)
                writer.writerow({
                    "step": step,
                    "timestamp": time.time(),
                    "left_shoulder_pan": observation["left_shoulder_pan.pos"],
                    "left_shoulder_lift": observation["left_shoulder_lift.pos"],
                    "left_elbow_flex": observation["left_elbow_flex.pos"],
                    "left_wrist_flex": observation["left_wrist_flex.pos"],
                    "left_wrist_roll": observation["left_wrist_roll.pos"],
                    "left_gripper": observation["left_gripper.pos"],
                    "right_shoulder_pan": observation["right_shoulder_pan.pos"],
                    "right_shoulder_lift": observation["right_shoulder_lift.pos"],
                    "right_elbow_flex": observation["right_elbow_flex.pos"],
                    "right_wrist_flex": observation["right_wrist_flex.pos"],
                    "right_wrist_roll": observation["right_wrist_roll.pos"],
                    "right_gripper": observation["right_gripper.pos"]
                })

            # 保存图像数据
            if args.save_images:
                save_inference_data(str(save_dir), 0, step, observation, robot_action)

            if args.save_video:
                for cam_name in ["global", "left_handeye", "right_handeye"]:
                    if cam_name in observation:
                        all_frames[cam_name].append(observation[cam_name])
                        video_writers[cam_name].append_data(observation[cam_name])

            # 可视化
            if args.visualize:
                from lerobot.utils.visualization_utils import log_rerun_data
                log_rerun_data(observation, robot_action)

            # 控制频率
            dt = time.time() - start_time
            sleep_time = 1.0 / args.fps - dt
            if sleep_time > 0:
                time.sleep(sleep_time)

            logger.info(f"Step {step+1}/{args.max_steps} completed in {dt:.2f}s")

        logger.info("✅ Episode completed successfully")

    except KeyboardInterrupt:
        logger.info("⚠️ Keyboard interrupt received")
    except Exception as e:
        logger.error(f"❌ Unexpected error: {e}")
        import traceback
        logger.error(traceback.format_exc())
    finally:
        # 释放资源
        if args.save_video:
            for cam_name, writer in video_writers.items():
                for frame in all_frames[cam_name]:
                    writer.append_data(frame)
                writer.close()
                logger.info(f"✅ Video saved: {save_dir / f'{cam_name}_video.mp4'}")

        logger.info("Disconnecting robot")
        robot.disconnect()

    logger.info(f"✅ Inference completed!")
    logger.info(f"Data saved to: {save_dir}")

    return True


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)