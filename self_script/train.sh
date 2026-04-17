export XLA_PYTHON_CLIENT_PREALLOCATE=false #关闭预分配显存
uv run scripts/train.py pi05_SO101 --exp-name=press_1 --overwrite