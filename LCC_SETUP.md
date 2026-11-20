# LCC_SETUP.md — verified setup for DeepKat on UK LCC (2026-11-19)

Everything below was run for real on LCC unless marked **PENDING**.

## Facts that drive the setup
- Login: `ssh msjo242@lcc.uky.edu` (campus network or UK VPN). Scheduler: Slurm. Never run training or tests on the login node; use `srun`/`sbatch`.
- **Home quota is 10 GB** (`lcc quotas` shows usage). Everything big goes in `$SCRATCH` (`/mnt/gpfs2_4m/scratch/msjo242`, 25 TB, files purged 90 days after last access, not backed up). Code lives in GitHub; copy final results back to the Mac.
- **The OS is old (glibc 2.17).** Many modern wheels (pyarrow >= 21, newest libcst, etc.) are unusable and would compile from source, and there is no Rust compiler. Always install with `uv pip install --only-binary :all:`.
- Therefore `trl`, `datasets`, and `pyarrow` are NOT installed on LCC. The code does not import them (verified with grep); the GRPO loop is custom.
- GPU: A100 80GB PCIe on `A2V80_ICE56M256_L`, account `gel_rhu285_f26cs667`, driver 550.54.14, bf16 supported. Compute nodes have internet. Partition max walltime is 3 days. Alternates: `H8V141_SAP112M2000_L` (probably H200), `V4V32_CAS40M192_L` (V100 32GB, no bf16).
- Python 3.13.3 (uv-managed interpreter, stored in `~/.local/share/uv/python`, small), torch 2.6.0+cu124, transformers 5.22.2, peft 0.21.2.

## Layout
```
$SCRATCH/bin/uv                   # uv binary
$SCRATCH/venvs/satb312            # venv
$SCRATCH/models/Qwen3-0.6B-Base   # model
$SCRATCH/DeepKat                  # repo checkout (models/Qwen3-0.6B-Base is a symlink to the model above)
$SCRATCH/.cache/{uv,pip}          # caches
```
Make sure `~/.bashrc` contains:
```bash
export PATH=$SCRATCH/bin:$PATH
export UV_CACHE_DIR=$SCRATCH/.cache/uv
export PIP_CACHE_DIR=$SCRATCH/.cache/pip
```

## One-time setup (the order that worked)
```bash
S=$SCRATCH; mkdir -p $S/bin $S/venvs $S/models $S/.cache
# uv: copy the binary into scratch (pip install uv in any env, then cp its bin/uv to $S/bin/uv)
export PATH=$S/bin:$PATH UV_CACHE_DIR=$S/.cache/uv

# repo (private; read-only deploy key ~/.ssh/id_ed25519_lcc added in GitHub repo settings)
cd $S && GIT_SSH_COMMAND="ssh -i ~/.ssh/id_ed25519_lcc" git clone git@github.com:mj-jones15/DeepKat.git
cd DeepKat && git config core.sshCommand "ssh -i ~/.ssh/id_ed25519_lcc"

# model (login node, one time)
hf download Qwen/Qwen3-0.6B-Base --local-dir $S/models/Qwen3-0.6B-Base
ln -sfn $S/models/Qwen3-0.6B-Base models/Qwen3-0.6B-Base

# environment
uv venv $S/venvs/satb312 --python 3.13.3
source $S/venvs/satb312/bin/activate
uv pip install torch==2.6.0 --extra-index-url https://download.pytorch.org/whl/cu124
uv pip install --only-binary :all: transformers==5.22.2 peft==0.21.2 accelerate music21 numpy pandas tqdm matplotlib pytest huggingface_hub
```
Verified result: `python -c "import torch, transformers, peft; ..."` prints `3.13.3 2.6.0+cu124 12.4 5.22.2 0.21.2`; `pytest 9.2.0`.

## Every session
```bash
source $SCRATCH/venvs/satb312/bin/activate && cd $SCRATCH/DeepKat
git pull        # after the user pushes from the Mac
```
Interactive GPU shell (smoke tests, quick checks):
```bash
srun -p A2V80_ICE56M256_L -A gel_rhu285_f26cs667 --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=00:20:00 --pty bash
```
GPU check (verified): `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"` prints `True NVIDIA A100 80GB PCIe True`.

## Known issues / PENDING
- **Tests:** `pytest -q tests/` failed with `ModuleNotFoundError: No module named 'src'` (the plain `pytest` command does not put the repo root on `sys.path`). Use `python -m pytest -q tests/`, or add a `pytest.ini` with `pythonpath = .`. Passing on the GPU node is **PENDING**.
- `requirements.txt` still lists `trl`, `datasets`, and pins `transformers`/`trl`/`peft`; on LCC `trl` and `datasets` are skipped. The agent should remove them if unused or move them to an optional file, and document the LCC install above in `README.md`.
- Slurm scripts must take `VENV`, `MODEL_PATH`, and the outputs directory as variables defaulting to the paths above (nothing hardcoded under `~`).
- Next on LCC (after the Mac-side Part A in HANDOFF.md is committed and pushed): 20-step SFT smoke test, 5-step GRPO smoke test (from an SFT/warmup adapter), then the full SFT run.