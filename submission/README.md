# tt-nanochat

Character-level NanoGPT trained on Tenstorrent hardware using ttml package from tt-metal.

## Prerequisites

- Tenstorrent blackhole (at least 1)
- tt-metal environment (TT_METAL_HOME set, venv activated)
- tt-train BUILT and available (`ttml` importable)

## Install

Environment variables (can ignore, the train script does this for you):
```bash
export TT_METAL_HOME="${TT_METAL_HOME:-$HOME/tt-metal}"
export LD_LIBRARY_PATH="${TT_METAL_HOME}/build_Release/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${TT_METAL_HOME}:${PYTHONPATH:-}"
```

Activate tt's environment, this one you do have to run:
```bash
source "$TT_METAL_HOME/python_env/bin/activate"
```

Also need ttml (python script should take care of this):
```bash
export PYTHONPATH="${TT_METAL_HOME}:${TT_METAL_HOME}/tt-train/sources:${PYTHONPATH:-}"
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## Configuration

All configuration is defined at the top of `train_ttml.py`:

| Section | Purpose |
|---------|---------|
| `TRAINING_CONFIG` | Batch size, learning rate, max steps, checkpoint interval, data path |
| `MODEL_CONFIG` | Embedding dim (`n_embd`), layers (`n_layer`), heads (`n_head`) |
| `DEVICE_CONFIG` | Device mesh shape, device IDs, DDP/TP parallelism flags |


### Multi-Device Setup

There's an `N_DEVICES` variable which you can change to be 1-4 depending on your setup.

note: heckpoints saved from multi-device runs are compatible with single-device inference; the checkpoint loader normalizes weight shapes automatically.

## Train

```bash
python train_ttml.py
```

Checkpoints are saved to `checkpoints/` by default.

**CLI options** (override inline config):

| Flag | Description |
|------|-------------|
| `--steps N` | Override max training steps |
| `--checkpoint-dir DIR` | Override checkpoint directory |
| `--resume` | Resume from latest checkpoint |
| `--dry-run` | Validate setup without training |

**Resume training:**
```bash
python train_ttml.py --resume
```

## Inference

```bash
python run_model.py --checkpoint checkpoints/tt_nanochat_final.pkl --prompt "Hello" --max-tokens 100
```

If no `--checkpoint` is specified, the script looks for the latest checkpoint in `checkpoints/tt_nanochat`.

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--prompt` | `"The "` | Text prompt to complete |
| `--max-tokens` | 80 | Number of tokens to generate |
| `--temperature` | 0.8 | Sampling temperature (0 = greedy) |
| `--top-k` | 50 | Top-k sampling (0 = full vocab) |
| `--seed` | 42 | Random seed |

## Project Structure

```
train_ttml.py       # Training config and script
run_model.py        # Inference
checkpoint.py       # Checkpoint save/load utilities
model/nanogpt.py      # NanoGPT model (ttml)
data/tokenizer_adapter.py
requirements.txt
```

## Expected Output

After training completes, you will find:

- `checkpoints/tt_nanochat_step_N.pkl` — periodic checkpoints
- `checkpoints/tt_nanochat_final.pkl` — final model

Running inference prints generated text to stdout with throughput stats.
