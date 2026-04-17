#!/usr/bin/env python3
"""
Realman机器人部署客户端 - 连接到OpenPI策略服务器
使用 pi05_realman 配置

硬件要求:
  - Realman 7轴机械臂 + 夹爪
  - Intel RealSense相机（2-3个：front + wrist + [可选] chest）

运行方式:
  1. 服务端（本地GPU机器）: uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_realman --policy.dir=<checkpoint_dir>
  2. 客户端（机器人端）:
     # 使用3个相机
     python deploy_realman_client.py --server_url ws://<server_ip>:8000 --camera_serials <front_sn> <wrist_sn> <chest_sn>
     # 使用2个相机（不使用chest）
     python deploy_realman_client.py --server_url ws://<server_ip>:8000 --camera_serials <front_sn> <wrist_sn> --no_chest_camera
"""

import argparse
import time
import numpy as np
import cv2
import pyrealsense2 as rs
from openpi_client import websocket_client_policy

# 导入Realman机械臂接口
try:
    from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e
except ImportError:
    print("警告: 未找到Realman SDK，请确保已安装")
    RoboticArm = None


def init_cameras(camera_serials, width=640, height=480, fps=30):
    """初始化RealSense相机"""
    ctx = rs.context()
    devices = list(ctx.query_devices())
    pipelines = []

    for serial in camera_serials:
        for device in devices:
            if device.get_info(rs.camera_info.serial_number) == serial:
                pipeline = rs.pipeline()
                config = rs.config()
                config.enable_device(serial)
                config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
                pipeline.start(config)
                pipelines.append(pipeline)
                print(f"✓ 相机 {serial} 已连接")
                break

    if len(pipelines) != len(camera_serials):
        raise RuntimeError(f"只找到 {len(pipelines)}/{len(camera_serials)} 个相机")

    time.sleep(1)
    for _ in range(30):  # 丢弃前30帧
        for p in pipelines:
            p.wait_for_frames()

    return pipelines


def get_camera_frames(pipelines):
    """获取相机图像 (BGR -> RGB转换)"""
    images = []
    for pipeline in pipelines:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            return None
        bgr_image = np.asanyarray(color_frame.get_data())
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        images.append(rgb_image)
    return images


def init_robot(ip, port=8080):
    """初始化Realman机械臂"""
    robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
    robot.rm_create_robot_arm(ip, port)
    result = robot.rm_get_current_arm_state()
    if result[0] != 0:
        raise RuntimeError(f"机械臂连接失败: {result[0]}")
    print(f"✓ 机械臂已连接 {ip}:{port}")
    return robot


def get_robot_state(robot):
    """获取机器人状态 (8维: 7关节 + 1夹爪)"""
    result = robot.rm_get_current_arm_state()
    if result[0] != 0:
        return None

    joints = np.array(result[1]['joint'], dtype=np.float32)

    gripper_result = robot.rm_get_gripper_state()
    gripper = float(gripper_result[1].get('actpos', 0)) if gripper_result[0] == 0 else 0.0

    return np.concatenate([joints, [gripper]])


def execute_action(robot, action, use_canfd=True):
    """执行动作"""
    joints = action[:7].tolist()
    gripper = int(np.clip(action[7], 1, 1000))

    if use_canfd:
        robot.rm_movej_canfd(joints, False, 0, 1, 60)
    else:
        robot.rm_movej(joints, 50, 0, 0, 1)

    robot.rm_set_gripper_position(gripper, False, 1)


def main(args):
    # 初始化硬件
    robot = init_robot(args.robot_ip, args.robot_port)
    pipelines = init_cameras(args.camera_serials, args.cam_width, args.cam_height)

    use_chest = len(pipelines) == 3
    print(f"使用 {len(pipelines)} 个相机 (chest_camera={'enabled' if use_chest else 'disabled'})")

    # 连接策略服务器
    print(f"连接服务器: {args.server_url}")
    policy = websocket_client_policy.WebsocketClientPolicy(args.server_url)
    print(f"✓ 服务器已连接")

    # 移动到初始位置
    if args.init_joints:
        print(f"移动到初始位置...")
        robot.rm_movej(args.init_joints, 20, 0, 0, 1)
        time.sleep(2)

    print(f"\n开始推理，每次执行前 {args.num_actions_exec} 个动作，按 Ctrl+C 停止\n")
    print("按 'q' 键退出，按 's' 键保存当前帧\n")

    cv2.namedWindow("Camera View", cv2.WINDOW_NORMAL)

    try:
        step = 0
        while True:
            t_start = time.time()

            # 采集观测
            images = get_camera_frames(pipelines)
            state = get_robot_state(robot)

            if images is None or state is None:
                continue

            # 实时显示相机图像 (需要转回BGR用于cv2显示)
            if use_chest:
                display = np.hstack([cv2.cvtColor(images[0], cv2.COLOR_RGB2BGR),
                                    cv2.cvtColor(images[1], cv2.COLOR_RGB2BGR),
                                    cv2.cvtColor(images[2], cv2.COLOR_RGB2BGR)])
                cv2.putText(display, "Front", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(display, "Wrist", (images[0].shape[1] + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(display, "Chest", (images[0].shape[1] * 2 + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                display = np.hstack([cv2.cvtColor(images[0], cv2.COLOR_RGB2BGR),
                                    cv2.cvtColor(images[1], cv2.COLOR_RGB2BGR)])
                cv2.putText(display, "Front", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(display, "Wrist", (images[0].shape[1] + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.putText(display, f"Step {step}", (10, display.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.imshow("Camera View", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n用户按 'q' 退出")
                break
            elif key == ord('s'):
                fname = f"frame_step{step}.png"
                cv2.imwrite(fname, display)
                print(f"已保存: {fname}")

            # 构造观测数据（符合 RealmanInputs 格式）
            obs = {
                "observation/image": images[0],  # front camera
                "observation/wrist_image": images[1],  # wrist camera
                "observation/state": state,
                "prompt": args.prompt,
            }

            # 只有在使用3个相机时才包含chest_image
            if use_chest:
                obs["observation/chest_image"] = images[2]

            # 推理
            t_infer = time.time()
            result = policy.infer(obs)
            actions = result["actions"]  # shape: (action_horizon, 8)
            infer_time = time.time() - t_infer

            # 执行前N个动作
            num_exec = min(args.num_actions_exec, len(actions))
            for i in range(num_exec):
                execute_action(robot, actions[i], args.use_canfd)

            total_time = time.time() - t_start
            print(f"Step {step}: 推理 {infer_time*1000:.1f}ms, "
                  f"执行 {num_exec} 个动作, 总计 {total_time*1000:.1f}ms")

            step += 1

    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        cv2.destroyAllWindows()
        print("清理资源...")
        for p in pipelines:
            p.stop()
        if args.reset_on_exit and args.init_joints:
            robot.rm_movej(args.init_joints, 15, 0, 0, 1)
        robot.rm_delete_robot_arm()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # 服务器配置
    parser.add_argument("--server_url", type=str, default="ws://localhost:8000",
                       help="策略服务器WebSocket地址")
    parser.add_argument("--prompt", type=str, default="Turn the knob inside the electrical box",
                       help="任务提示词")

    # 机器人配置
    parser.add_argument("--robot_ip", type=str, default="192.168.1.18")
    parser.add_argument("--robot_port", type=int, default=8080)
    parser.add_argument("--init_joints", type=float, nargs=7,
                       default=[15.022, 17.552, -8.356, -112.476, 2.656, 2.709, -11.533])

    # 相机配置
    parser.add_argument("--camera_serials", type=str, nargs="+", required=True,
                       help="相机序列号 [front wrist] 或 [front wrist chest]")
    parser.add_argument("--cam_width", type=int, default=640)
    parser.add_argument("--cam_height", type=int, default=480)

    # 控制参数
    parser.add_argument("--num_actions_exec", type=int, default=50,
                       help="每次推理执行的动作数量")
    parser.add_argument("--use_canfd", action="store_true", default=False)
    parser.add_argument("--reset_on_exit", action="store_true")

    args = parser.parse_args()

    # 验证相机数量
    if len(args.camera_serials) not in [2, 3]:
        parser.error("camera_serials 必须提供2个或3个相机序列号")

    main(args)
