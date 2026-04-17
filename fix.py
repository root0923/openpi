#!/usr/bin/env python3
"""
修复button数据集的info.json，使其与Being-H期望的格式匹配

问题：Being-H代码期望使用 {episode_chunk} 作为格式化参数
但lerobot生成的数据集使用 {chunk_index}

解决：将 chunk_index 替换为 episode_chunk
"""

import json
import sys
from pathlib import Path

def fix_info_json(dataset_path: str):
    """修复info.json中的路径格式"""
    info_path = Path(dataset_path) / "meta" / "info.json"

    if not info_path.exists():
        print(f"❌ 错误: 找不到 {info_path}")
        sys.exit(1)

    # 读取info.json
    print(f"📖 读取: {info_path}")
    with open(info_path, 'r') as f:
        info = json.load(f)

    # 显示原始路径
    print("\n原始路径格式:")
    print(f"  data_path:  {info.get('data_path', 'N/A')}")
    print(f"  video_path: {info.get('video_path', 'N/A')}")

    # 修改路径格式
    if 'data_path' in info:
        info['data_path'] = info['data_path'].replace('{chunk_index', '{episode_chunk')

    if 'video_path' in info:
        info['video_path'] = info['video_path'].replace('{chunk_index', '{episode_chunk')

    # 显示修改后的路径
    print("\n修改后的路径格式:")
    print(f"  data_path:  {info.get('data_path', 'N/A')}")
    print(f"  video_path: {info.get('video_path', 'N/A')}")

    # 备份原文件
    backup_path = info_path.with_suffix('.json.backup')
    print(f"\n💾 备份原文件到: {backup_path}")
    with open(backup_path, 'w') as f:
        json.dump(json.load(open(info_path)), f, indent=2)

    # 保存修改后的文件
    print(f"💾 保存修改后的文件: {info_path}")
    with open(info_path, 'w') as f:
        json.dump(info, f, indent=2)

    print("\n✅ 修复完成！")
    print("\n如果需要恢复原文件，运行:")
    print(f"  cp {backup_path} {info_path}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]
    else:
        # 默认路径
        dataset_path = "/home/ysy/.cache/huggingface/lerobot/Jezetek/single_open_close_ee"

    print(f"🔧 修复数据集: {dataset_path}\n")
    fix_info_json(dataset_path)
