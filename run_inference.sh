#!/bin/bash

# 在OpenPI目录下使用uv环境运行推理脚本

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

echo "=== 正在使用uv环境运行OpenPI BI-SO101推理 ==="
echo "脚本目录: $SCRIPT_DIR"
echo "Python环境: $(uv which python)"
echo "="$(printf '%.0s-' {1..60})

# 检查uv是否可用
if ! command -v uv &> /dev/null; then
    echo "错误: 未找到uv命令"
    echo "请检查是否已正确安装uv: cargo install uv"
    exit 1
fi

# 检查推理脚本是否存在
INFER_SCRIPT="$SCRIPT_DIR/infer_bi_so101.py"
if [ ! -f "$INFER_SCRIPT" ]; then
    echo "错误: 推理脚本不存在: $INFER_SCRIPT"
    exit 1
fi

# 检查checkpoint目录
CHECKPOINT_DIR="$SCRIPT_DIR/checkpoints/pi05_bi_so101/my_experiment/19999"
if [ ! -d "$CHECKPOINT_DIR" ]; then
    echo "错误: Checkpoint目录不存在: $CHECKPOINT_DIR"
    exit 1
fi

# 检查lerobot目录是否存在
LEROBOT_DIR="$SCRIPT_DIR/../lerobot"
if [ ! -d "$LEROBOT_DIR" ]; then
    echo "错误: Lerobot目录不存在: $LEROBOT_DIR"
    echo "期望位置: $SCRIPT_DIR/../lerobot"
    exit 1
fi

# 运行推理脚本
echo "开始推理..."
echo

uv run python "$INFER_SCRIPT" \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --prompt "Open the protective cover, press the button, and then close the protective cover" \
    --save_dir ./inference_results \
    --max_steps 100 \
    --fps 10 \
    --save_images \
    --save_video

if [ $? -eq 0 ]; then
    echo "="$(printf '%.0s-' {1..60})
    echo "✅ 推理完成！"
    echo "结果已保存到: $SCRIPT_DIR/inference_results"
else
    echo "="$(printf '%.0s-' {1..60})
    echo "❌ 推理失败！"
    echo "检查inference.log获取详细信息"
    exit 1
fi