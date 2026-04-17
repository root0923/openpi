import pandas as pd
import json
import os
# 读取 parquet 文件
data_path = "/home/ysy/.cache/huggingface/lerobot/EverNorif/so101_test_orange_pick_v1/data/chunk-000/file-000.parquet"
meta_path = "/home/ysy/.cache/huggingface/lerobot/EverNorif/so101_test_orange_pick_v1/meta"
df = pd.read_parquet(data_path)
# 统计每个 episode 的信息
episodes = []
for ep_idx in sorted(df['episode_index'].unique()):
    ep_data = df[df['episode_index'] == ep_idx]
    episode_info = {
        "episode_index": int(ep_idx),
        "tasks": ["Grab orange and place into plate"],
        "length": int(len(ep_data))
    }
    episodes.append(episode_info)
# 写入 episodes.jsonl
output_file = os.path.join(meta_path, "episodes.jsonl")
with open(output_file, 'w') as f:
    for ep in episodes:
        f.write(json.dumps(ep) + '\n')
print(f"Created {output_file}")
print(f"Total episodes: {len(episodes)}")
for ep in episodes:
    print(f"  Episode {ep['episode_index']}: {ep['length']} frames")