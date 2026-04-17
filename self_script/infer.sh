export XLA_PYTHON_CLIENT_PREALLOCATE=false #关闭预分配显存
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_so101 \
    --policy.dir=/home/ysy/robotics/VLA/openpi/checkpoints/pi05_so101/my_experiment/19999
