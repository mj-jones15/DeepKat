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
1. **Load cluster modules and create venv:**
   ```bash
   module load python/3.11  # or appropriate cluster python module
   module load cuda/12.1    # or matching CUDA toolkit version
   python3 -m venv venv
   source venv/bin/activate
   ```
2. **Install PyTorch with CUDA support:**
   ```bash
   # Install torch matching your cluster's CUDA driver (e.g. cu121):
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   ```
   Verify CUDA availability:
   ```bash
   python -c "import torch; print('CUDA available:', torch.cuda.is_available(), 'Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
   ```
3. **Install project dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Pre-download model weights (on a node with internet access):**
   Compute nodes often have no external network access. Download `Qwen/Qwen3-0.6B-Base` before submitting jobs:
   ```bash
   huggingface-cli download Qwen/Qwen3-0.6B-Base --local-dir models/Qwen3-0.6B-Base
   ```

---

## 2. Running Slurm Jobs on LCC

Each job script in `slurm/` has cluster parameters at the top (`PARTITION`, `ACCOUNT`, `GPU_GRES`, `TIME`). Fill these in according to your allocation before submitting.

### A. SFT Training (B1 Baseline)
```bash
sbatch slurm/sft.sh
```
*Note:* Automatically resumes if an existing checkpoint exists in `outputs/checkpoints/sft_bach/`.

### B. Warmup Training (B3/C3 Format Warmup)
```bash
sbatch slurm/warmup.sh
```

### C. GRPO RL Training (B2, B3, C2, C3)
```bash
# Baseline B2 (rules reward, cold start):
RUN_NAME=b2_rules REWARD_TYPE=rules sbatch slurm/grpo.sh

# Baseline B3 (rules reward, initialized from warmup):
RUN_NAME=b3_warmup_rules REWARD_TYPE=rules INITIAL_CHECKPOINT=outputs/checkpoints/warmup sbatch slurm/grpo.sh

# Run C2 (custom reward, cold start):
RUN_NAME=c2_custom REWARD_TYPE=custom sbatch slurm/grpo.sh

# Run C3 (custom reward, initialized from warmup):
RUN_NAME=c3_warmup_custom REWARD_TYPE=custom INITIAL_CHECKPOINT=outputs/checkpoints/warmup sbatch slurm/grpo.sh
```

### D. Model Evaluation
```bash
CHECKPOINT=outputs/checkpoints/sft_bach SPLIT=test sbatch slurm/eval.sh
```

---

## 3. Local Smoke Tests
Before submitting to LCC, verify scripts locally with smoke tests:
```bash
# 20-step SFT smoke test:
python src/sft.py --smoke

# 5-step GRPO smoke test:
python src/grpo.py --smoke
```
