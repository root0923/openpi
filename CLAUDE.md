# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Development Setup
```bash
# Clone with submodules
git clone --recurse-submodules git@github.com:Physical-Intelligence/openpi.git
git submodule update --init --recursive

# Install dependencies (uv required)
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

### Linting and Formatting
```bash
# Run ruff linter with auto-fix
uv run ruff check --fix .

# Run ruff formatter
uv run ruff format .

# Install pre-commit hooks (recommended)
uv run pre-commit install

# Run pre-commit on all files
uv run pre-commit run --all-files
```

### Testing
```bash
# Run all tests
uv run pytest

# Run tests in specific directory
uv run pytest src/openpi/models/
uv run pytest scripts/

# Run specific test file
uv run pytest src/openpi/transforms_test.py

# Run with verbose output
uv run pytest -v
```

### Training

**JAX Training:**
```bash
# Compute normalization statistics first (required before training)
uv run scripts/compute_norm_stats.py --config-name <config_name>

# Single GPU training
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py <config_name> --exp-name=<experiment_name>

# Multi-GPU with FSDP (fully-sharded data parallel)
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py <config_name> --exp-name=<experiment_name> --fsdp-devices=<num_gpus>

# Resume training
uv run scripts/train.py <config_name> --exp-name=<experiment_name> --resume

# Overwrite existing checkpoints
uv run scripts/train.py <config_name> --exp-name=<experiment_name> --overwrite
```

**PyTorch Training:**
```bash
# Single GPU
uv run scripts/train_pytorch.py <config_name> --exp_name <experiment_name>

# Multi-GPU (single node)
uv run torchrun --standalone --nnodes=1 --nproc_per_node=<num_gpus> scripts/train_pytorch.py <config_name> --exp_name <experiment_name>

# Resume from checkpoint
uv run scripts/train_pytorch.py <config_name> --exp_name <experiment_name> --resume

# Multi-node training
uv run torchrun \
    --nnodes=<num_nodes> \
    --nproc_per_node=<gpus_per_node> \
    --node_rank=<rank_of_node> \
    --master_addr=<master_ip> \
    --master_port=<port> \
    scripts/train_pytorch.py <config_name> --exp_name=<experiment_name>
```

### Inference

**Policy Server:**
```bash
# Serve a trained model
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=<config_name> \
    --policy.dir=<checkpoint_directory>
```

**Direct Python API:**
```python
from openpi.training import config as _config
from openpi.policies import policy_config

config = _config.get_config("pi05_droid")
policy = policy_config.create_trained_policy(config, checkpoint_dir)
action_chunk = policy.infer(observation)
```

### PyTorch-Specific Setup
```bash
# Convert JAX checkpoint to PyTorch
uv run examples/convert_jax_model_to_pytorch.py \
    --checkpoint_dir /path/to/jax/checkpoint \
    --config_name <config_name> \
    --output_path /path/to/pytorch/checkpoint

# Apply transformers library patches (required for PyTorch)
cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
```

## Architecture

### Core Components

**Models** (`src/openpi/models/`)
- Contains JAX implementations of π₀, π₀-FAST, and π₀.₅ models
- `model.py`: Base classes, `Observation` and `Actions` types, preprocessing functions
- `pi0.py`: π₀ and π₀.₅ flow matching models (differentiated by `pi05` config flag)
- `pi0_fast.py`: π₀-FAST autoregressive model with FAST action tokenizer
- `gemma.py`, `siglip.py`: Vision-language backbones
- `tokenizer.py`: Text and action tokenization
- `lora.py`: Low-rank adaptation for parameter-efficient fine-tuning

**Models PyTorch** (`src/openpi/models_pytorch/`)
- PyTorch implementations parallel to JAX versions
- `pi0_pytorch.py`: Pure PyTorch π₀ model
- `gemma_pytorch.py`: PyTorch Gemma with expert architecture
- `transformers_replace/`: Patches for Hugging Face transformers (AdaRMS, precision control, KV cache)

**Policies** (`src/openpi/policies/`)
- Bridges models and robot platforms
- `policy.py`: Core `Policy` class wrapping models for inference with transform pipelines
- `policy_config.py`: Factory for creating trained policies (auto-detects JAX vs PyTorch)
- Robot-specific adapters: `aloha_policy.py`, `droid_policy.py`, `libero_policy.py`, `so101_policy.py`
  - Each contains `<Robot>Inputs` and `<Robot>Outputs` transforms
  - Converts robot observations to model format and model actions back to robot commands

**Training** (`src/openpi/training/`)
- `config.py`: Comprehensive configuration system with pre-defined configs
  - `TrainConfig`: Main config with model, optimizer, data, and training settings
  - Data config factories: `LeRobotAlohaDataConfig`, `LeRobotLiberoDataConfig`, `RLDSDroidDataConfig`, etc.
  - Pre-defined configs: `pi0_base`, `pi0_fast_base`, `pi05_base`, domain-specific fine-tuning configs
- `data_loader.py`: Dataset abstractions supporting LeRobot and RLDS formats
- `checkpoints.py`: Checkpoint save/load (Orbax format for JAX, safetensors for PyTorch)
- `optimizer.py`: Optimizer and learning rate schedule configs
- `weight_loaders.py`: Flexible weight initialization (from scratch, checkpoint, pretrained base)

**Shared** (`src/openpi/shared/`)
- `normalize.py`: Normalization utilities (z-score and quantile normalization)
- `download.py`: Asset downloading with caching (GCS, HuggingFace)
- `image_tools.py`: Image preprocessing utilities
- `nnx_utils.py`: Flax NNX utilities including JIT compilation

**Transforms** (`src/openpi/transforms.py`)
- Composable data transformation pipeline
- `Group`: Container for input and output transforms
- Standard transforms: `ResizeImages`, `TokenizePrompt`, `PadStatesAndActions`, `Normalize`, etc.
- Robot-specific transforms integrated here

**Serving** (`src/openpi/serving/`)
- `websocket_policy_server.py`: WebSocket server for remote inference
- Enables off-robot policy execution with action streaming

### Model Variants

**π₀ (Pi0)**: Flow matching model
- Continuous action prediction using flow-based distribution
- PaliGemma 2B vision-language backbone + Gemma 300M action expert
- Time MLP for flow timestep injection

**π₀-FAST (Pi0-FAST)**: Autoregressive model
- Tokenizes actions using FAST tokenizer and generates autoregressively
- Faster inference than π₀
- Left-to-right generation with attention masking

**π₀.₅ (Pi0.5)**: Enhanced π₀ with knowledge insulation
- Uses AdaRMSNorm for flow timestep injection instead of time MLP
- Discrete state tokenization for better generalization
- Improved open-world performance
- Shares code with π₀ (differentiated by `pi05=True` in config)

### Data Flow

**Training Pipeline:**
1. Raw data (LeRobot or RLDS format)
2. Data loader batching and shuffling
3. Input transforms (repack, resize, tokenize, pad)
4. Normalization (using precomputed stats from `compute_norm_stats.py`)
5. Model forward pass → loss computation
6. Optimizer update
7. Checkpoint saving (params/, norm_stats.json, metadata)

**Inference Pipeline:**
1. Load checkpoint via `policy_config.create_trained_policy()`
   - Auto-detects JAX (params/) vs PyTorch (model.safetensors)
2. Apply same transform pipeline as training
3. Model samples actions (flow matching or autoregressive)
4. Output transforms (denormalize, robot-specific formatting)
5. Execute on robot

### Configuration System

Configs are frozen dataclasses organized hierarchically:
- `TrainConfig` contains model, data, optimizer, and training configs
- Access pre-defined configs via `_config.get_config(config_name)`
- Available configs include base models and domain-specific fine-tuning variants
- Config names use fuzzy matching for convenience

### Key Design Patterns

1. **Transform Pipeline**: All data preprocessing is composable via `transforms.Group` with separate input/output transforms
2. **Robot Abstraction**: Platform-specific I/O handling via `<Robot>Inputs` and `<Robot>Outputs` transforms
3. **Dual Framework Support**: Seamless JAX/PyTorch via auto-detection and shared interfaces
4. **Configuration as Code**: All hyperparameters in frozen dataclasses, fully typed
5. **Flexible Checkpointing**: Load full or partial weights, supports base model reloading for fine-tuning

## Important Notes

### Environment Variables
- `XLA_PYTHON_CLIENT_MEM_FRACTION`: Controls GPU memory usage for JAX (set to 0.9 for training)
- `OPENPI_DATA_HOME`: Override default cache directory for downloaded assets (defaults to `~/.cache/openpi`)
- `GIT_LFS_SKIP_SMUDGE=1`: Required during installation to avoid LeRobot LFS issues

### Checkpoints
- Base model checkpoints are in `gs://openpi-assets/checkpoints/`
- Auto-downloaded and cached on first use
- Checkpoint structure: `params/` (JAX) or `model.safetensors` (PyTorch), `norm_stats.json`, `assets/`, `metadata.json`

### Normalization Statistics
- Must run `compute_norm_stats.py` before training on new datasets
- Stats are saved in checkpoint `assets/` directory
- Can reload stats from base model for fine-tuning (see `weight_loaders.py`)

### PyTorch vs JAX
- JAX: Original implementation, mixed precision training (float32 weights, bfloat16 activations)
- PyTorch: Full bfloat16 or float32 training (no mixed precision yet), uses torch.compile for speed
- PyTorch requires transformers library patches: `cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/`
- Policy loading auto-detects framework (JAX if `params/` exists, PyTorch if `model.safetensors` exists)

### Multi-GPU Training
- **JAX**: Use `--fsdp-devices=<num_gpus>` for fully-sharded data parallelism
- **PyTorch**: Use `torchrun` with `--nproc_per_node=<num_gpus>` for DDP
- Single-node only for JAX; PyTorch supports multi-node

### Code Quality
- Use `ruff` for linting and formatting (enforced by pre-commit hooks)
- Line length: 120 characters
- Sorted imports with force-single-line style
- Test paths: `src/`, `scripts/`, `packages/`

### Common Gotchas
- Always compute norm stats before training (`compute_norm_stats.py`)
- Set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` for JAX training to avoid OOM
- Use `GIT_LFS_SKIP_SMUDGE=1` during installation
- PyTorch requires transformers library patches
- Config names support fuzzy matching (typos are auto-corrected)
