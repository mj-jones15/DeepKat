# DeepKat: SATB A Cappella Harmonization with LLMs and RL

Post-training a small language model (`Qwen/Qwen3-0.6B-Base`) for 8-bar 4-part SATB harmonization using LoRA, Supervised Fine-Tuning (SFT), and Group Relative Policy Optimization (GRPO).

---

## 1. Environment Setup

### A. Apple Silicon Mac (Local Development & Smoke Tests)
1. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
2. **Install PyTorch for macOS (default MPS support):**
   ```bash
   pip install torch torchvision torchaudio
   ```
   Verify MPS support:
   ```bash
   python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
   ```
3. **Install project dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

### B. LCC Cluster (Slurm + CUDA)
Full notes: `LCC_SETUP.md`. Key constraints: home quota is 10 GB, so everything lives in `$SCRATCH`;
the OS is old (glibc 2.17), so install wheels only (`--only-binary :all:`) with `uv`. `trl`, `datasets` and
`pyarrow` have no usable wheels there and are not imported by the code (see `requirements-optional.txt`).
Never run tests or training on the login node; use `srun`/`sbatch`.

Layout: `$SCRATCH/bin/uv`, `$SCRATCH/venvs/satb312` (Python 3.13.3, torch 2.6.0+cu124),
`$SCRATCH/models/Qwen3-0.6B-Base`, `$SCRATCH/DeepKat` (repo; `models/Qwen3-0.6B-Base` symlinks to the model).

`~/.bashrc`:
```bash
export PATH=$SCRATCH/bin:$PATH
export UV_CACHE_DIR=$SCRATCH/.cache/uv
export PIP_CACHE_DIR=$SCRATCH/.cache/pip
```

One-time setup:
```bash
S=$SCRATCH; mkdir -p $S/bin $S/venvs $S/models $S/.cache
# uv: pip install uv in any env, then copy its bin/uv to $S/bin/uv
export PATH=$S/bin:$PATH UV_CACHE_DIR=$S/.cache/uv

# repo (private; read-only deploy key ~/.ssh/id_ed25519_lcc)
cd $S && GIT_SSH_COMMAND="ssh -i ~/.ssh/id_ed25519_lcc" git clone git@github.com:mj-jones15/DeepKat.git
cd DeepKat && git config core.sshCommand "ssh -i ~/.ssh/id_ed25519_lcc"

# model (login node, one time)
hf download Qwen/Qwen3-0.6B-Base --local-dir $S/models/Qwen3-0.6B-Base
ln -sfn $S/models/Qwen3-0.6B-Base models/Qwen3-0.6B-Base

# environment
uv venv $S/venvs/satb312 --python 3.13.3
source $S/venvs/satb312/bin/activate
uv pip install torch==2.6.0 --extra-index-url https://download.pytorch.org/whl/cu124
uv pip install --only-binary :all: -r requirements.txt
```

Every session:
```bash
source $SCRATCH/venvs/satb312/bin/activate && cd $SCRATCH/DeepKat && git pull
mkdir -p outputs/slurm
```
Interactive GPU shell:
```bash
srun -p A2V80_ICE56M256_L -A gel_rhu285_f26cs667 --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=00:20:00 --pty bash
```

---

## 2. Running Slurm Jobs on LCC

Partition/account/GPU/time are set in the `#SBATCH` lines of each script (A2V80_ICE56M256_L, gel_rhu285_f26cs667).
Submit from the repo root (`$SCRATCH/DeepKat`). `VENV` and `MODEL_PATH` default to the `$SCRATCH` layout above; override at submit time if needed. Every training job checkpoints and resumes automatically: resubmit the same command.
bf16 is the default on GPUs that support it (fp32 on Mac/CPU/V100).

```bash
sbatch slurm/sft.sh       # B1: Bach SFT (2 epochs) + Gate 3 -> outputs/checkpoints/sft_bach
sbatch slurm/warmup.sh    # format warmup for B3/C3     -> outputs/checkpoints/warmup

# GRPO (INITIAL_CHECKPOINT is the start point AND the frozen KL reference)
RUN_NAME=b2_rules         REWARD_TYPE=rules  INITIAL_CHECKPOINT=outputs/checkpoints/sft_bach sbatch slurm/grpo.sh
RUN_NAME=b3_warmup_rules  REWARD_TYPE=rules  INITIAL_CHECKPOINT=outputs/checkpoints/warmup   sbatch slurm/grpo.sh
RUN_NAME=c2_custom        REWARD_TYPE=custom INITIAL_CHECKPOINT=outputs/checkpoints/sft_bach sbatch slurm/grpo.sh
RUN_NAME=c3_warmup_custom REWARD_TYPE=custom INITIAL_CHECKPOINT=outputs/checkpoints/warmup   sbatch slurm/grpo.sh

# Evaluation (appends a row to outputs/results.csv)
METHOD=B0 TWO_SHOT=1 sbatch slurm/eval.sh                     # B0 (2-shot base)
METHOD=B1 CHECKPOINT=outputs/checkpoints/sft_bach sbatch slurm/eval.sh  # B1

# Checkpoint 1 follow-ups, all chained with dependencies (run once, on the login node):
bash slurm/checkpoint1.sh
# Reward signal check on the C2/C3 starting points (review before the final chain):
sbatch slurm/diagnostics.sh
# Final runs: C2/C3 GRPO, every eval (test + essen + Bach reference + snapshots), exports, listening set, report:
bash slurm/final.sh
# After the listening test (fill in outputs/listening/ratings.csv):
python src/listening.py
# Figures + tables from every log -> outputs/report/ (also the last job of the chain):
sbatch slurm/report.sh
```
Logs: `outputs/slurm/<job>_<id>.log`, per-run `outputs/<run_name>/log.csv`.

---

## 3. Smoke Tests
```bash
python -m pytest -q
python src/sft.py --smoke                     # 20 micro-batch steps; saves outputs/checkpoints/sft_smoke
python src/grpo.py --smoke --run_name smoke --initial_checkpoint outputs/checkpoints/sft_smoke   # 5 GRPO steps
```
