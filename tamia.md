# TamIA migration runbook

This file is for bringing the `generalization_slope_different_order` worktree
up on TamIA, then running the same GRPO/SciKnowEval experiments there.

The current local launch scripts were written for the Mila cluster and contain
Mila-specific absolute paths:

- `run_scieval_seed.sh` activates
  `/home/mila/a/aghajohm/scratch/envs/gs_vllm017/bin/activate`
- `run_scieval_seed.sh` writes caches/checkpoints under
  `/home/mila/a/aghajohm/scratch`
- `submit_scieval_seeds.sh` sets
  `REPO=/home/mila/a/aghajohm/repos/generalization_slope_different_order`
- `slurm_scieval_seed_job.sh` uses Mila partition/GRES:
  `--partition=long --gres=gpu:a100l:1`
- `slurm_scieval_seed_job.sh` writes logs under
  `/home/mila/a/aghajohm/scratch/slurm_logs`

So the first TamIA task is not "just submit the same sbatch"; it is to probe
TamIA's module/GPU/container setup, build a clean Python environment, then add
TamIA-specific path/resource overrides or a small TamIA wrapper.

## Known TamIA / Alliance facts

Sources checked 2026-04-29:

- TamIA's official Alliance wiki page is at
  `https://docs.alliancecan.ca/wiki/TamIA/en`, but it was protected by an
  anti-bot gate from this environment. Re-check it manually from your browser
  or from TamIA.
- Alliance systems use Lmod modules for most system software. Python packages
  are commonly installed into user/group environments, with many binary wheels
  available under the Alliance wheelhouse at
  `/cvmfs/soft.computecanada.ca/custom/python/wheelhouse/`.
- Docker is not available on Alliance clusters; Apptainer is the supported
  container path when containers are needed.
- Jobs should run on compute nodes via Slurm, not on login nodes. Use login
  nodes only for lightweight commands, file edits, git, module inspection, and
  job submission.
- Searchable Mila/Alliance cheat-sheet snippets list TamIA as an H100-80GB
  cluster, apparently 4 GPUs per node, with no unrestricted internet on compute
  nodes and limited proxy support. Treat this as a hypothesis until verified
  on TamIA with Slurm commands.
- TamIA's public portal labels four login nodes as `tamia1..tamia4`, but the
  public DNS names observed from outside the cluster are `tamia.ecpia.ca` /
  `tamia.alliancecan.ca` for round-robin login and direct names like
  `tamia1.ecpia.ca`, `tamia2.ecpia.ca`, `tamia3.ecpia.ca`. Do not use
  `tamia1.tamia.ecpia.ca`; that name did not resolve.

## What to run on TamIA login node first

Run these after cloning/pulling the repo on TamIA. These commands are intended
to be safe on login nodes.

To always land on the first login node from your laptop/workstation, use:

```bash
ssh USER@tamia1.ecpia.ca
```

Optional `~/.ssh/config` alias:

```sshconfig
Host tamia-login-1
    HostName tamia1.ecpia.ca
    User USER
```

Then connect with:

```bash
ssh tamia-login-1
```

```bash
cd /path/to/generalization_slope_different_order

hostname
whoami
pwd

module --version
module avail python 2>&1 | head -80
module avail cuda 2>&1 | head -80
module avail StdEnv 2>&1 | head -80
module avail apptainer 2>&1 | head -80

sinfo -o "%P %a %l %D %c %m %G %f" | head -80
scontrol show partition | sed -n '1,220p'

echo "HOME=$HOME"
echo "SCRATCH=$SCRATCH"
echo "PROJECT=$PROJECT"
echo "SLURM_TMPDIR=$SLURM_TMPDIR"
df -h "$HOME" "${SCRATCH:-$HOME}" "${PROJECT:-$HOME}" 2>/dev/null

git status --short
git rev-parse --show-toplevel
```

Save the output in the chat when asking Codex to adapt the launcher. The two
most important unknowns are:

- the correct Slurm GPU request syntax, for example `--gres=gpu:h100:1`,
  `--gpus-per-node=1`, or a site-specific H100 GRES name;
- the available Python/CUDA module versions and whether a container is easier
  than a bare venv.

## Minimal compute-node probe

Do not run GPU/PyTorch checks on the login node. Submit a short diagnostic job
once the correct partition/GRES is known. Replace the `#SBATCH` resource lines
using the output of `sinfo`/`scontrol`.

Create `tamia_probe.sbatch`:

```bash
#!/bin/bash
#SBATCH --job-name=tamia-probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:h100:1
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euxo pipefail

hostname
date
env | sort | grep -E '^(SLURM|CUDA|NVIDIA|SCRATCH|PROJECT|HOME)=' || true
module list || true
nvidia-smi
nvidia-smi topo -m || true
which python || true
python --version || true
```

Submit and inspect:

```bash
sbatch tamia_probe.sbatch
squeue -u "$USER"
# after it finishes:
cat tamia-probe-*.out
cat tamia-probe-*.err
```

If `nvidia-smi` shows H100 80GB devices, record the driver CUDA version from
the top right of `nvidia-smi`. For H100, prefer a PyTorch/vLLM stack with CUDA
12.x wheels. H100 requires Hopper-compatible kernels; old CUDA 11.x builds are
more likely to cause vLLM/flash-attn issues.

## Recommended environment strategy

Use a bare Python virtualenv first if TamIA allows package downloads from the
login node. Use Apptainer if wheel compilation or vLLM/flash-attn compatibility
becomes painful.

### Option A: Python venv on TamIA

Probe modules first, then choose a Python version. Python 3.11 is a pragmatic
default because current PyTorch/vLLM wheels generally support it well.

```bash
module purge
module load StdEnv
module load python/3.11
# Load cuda only if TamIA exposes it as a module and the PyTorch/vLLM install
# path needs local CUDA headers/tools. PyTorch wheels bundle their CUDA runtime.
# module load cuda/12.4

python -m venv "$SCRATCH/envs/gs_tamia"
source "$SCRATCH/envs/gs_tamia/bin/activate"
python -m pip install --upgrade pip setuptools wheel packaging ninja
```

Install PyTorch first, then vLLM, then repo dependencies:

```bash
# Choose the CUDA wheel index to match the installed driver. cu124 is a safe
# first try on H100 if the driver is new enough.
pip install --index-url https://download.pytorch.org/whl/cu124 \
    torch torchvision torchaudio

pip install "vllm==0.8.4"
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
pip install -e .
```

If `flash-attn` builds from source and fails, do not spend hours debugging on
the login node. Switch to Apptainer or find a prebuilt wheel compatible with
TamIA's Python/CUDA/PyTorch combination.

Basic import check, still safe on login if it only imports modules:

```bash
python - <<'PY'
import torch, transformers, vllm, ray, peft, verl
print("torch", torch.__version__, "cuda build", torch.version.cuda)
print("cuda available on this node", torch.cuda.is_available())
print("vllm", vllm.__version__)
print("ray", ray.__version__)
PY
```

Then submit a GPU import check through Slurm:

```bash
cat > tamia_torch_probe.sbatch <<'EOF'
#!/bin/bash
#SBATCH --job-name=tamia-torch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --gres=gpu:h100:1
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euxo pipefail
module purge
module load StdEnv
module load python/3.11
source "$SCRATCH/envs/gs_tamia/bin/activate"
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda build", torch.version.cuda)
print("cuda available", torch.cuda.is_available())
print("device count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    print((x @ x).float().mean().item())
PY
EOF

sbatch tamia_torch_probe.sbatch
```

### Option B: Apptainer

Use this if bare venv installation fails around CUDA extension packages. The
Alliance docs say Docker is not available on their clusters and Apptainer is
the supported route.

Practical first image candidates:

- an NVIDIA PyTorch container with CUDA 12.x, if TamIA can pull/cache it;
- a vLLM OpenAI image converted to a `.sif`, if compatible with TamIA's driver;
- a local `.sif` built elsewhere and copied to TamIA scratch/project storage.

Skeleton:

```bash
module purge
module load apptainer

mkdir -p "$SCRATCH/containers" "$SCRATCH/apptainer-cache"
export APPTAINER_CACHEDIR="$SCRATCH/apptainer-cache"

# Example only; choose the real image after checking TamIA docs/modules.
# apptainer pull "$SCRATCH/containers/pytorch.sif" docker://nvcr.io/nvidia/pytorch:25.01-py3

apptainer exec --nv \
    --bind "$PWD":"$PWD" \
    --bind "$SCRATCH":"$SCRATCH" \
    "$SCRATCH/containers/pytorch.sif" \
    bash -lc 'cd "$PWD" && python -m pip install -e . && python -c "import torch; print(torch.__version__, torch.cuda.is_available())"'
```

For production, put the `apptainer exec --nv ... bash run_scieval_seed.sh`
call inside the Slurm job script, not on the login node.

## Launcher adaptation checklist

Once Codex is running on TamIA in this repo, adapt the launcher before any real
experiment submission.

Preferred patch:

- Add environment-variable defaults to `run_scieval_seed.sh`:
  - `VENV_PATH=${VENV_PATH:-/current/mila/default}` then `source "$VENV_PATH/bin/activate"`
  - `SCRATCH_ROOT=${SCRATCH_ROOT:-/home/mila/a/aghajohm/scratch}`
  - `HF_HOME=${HF_HOME:-${SCRATCH_ROOT}/hf_home}`
  - `TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-${SCRATCH_ROOT}/torchinductor_cache}`
- Change `SCRATCH=/home/mila/a/aghajohm/scratch` to
  `SCRATCH=${SCRATCH_ROOT:-${SCRATCH:-$HOME/scratch}}`.
- Make `submit_scieval_seeds.sh` derive `REPO` from its own location:
  `REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"`.
- Make the Slurm log directory configurable:
  `SLURM_LOG_DIR=${SLURM_LOG_DIR:-${SCRATCH_ROOT}/slurm_logs}`.
- Either create `slurm_scieval_seed_job_tamia.sh` or make the existing Slurm
  script configurable for:
  - `SBATCH --partition`
  - GPU GRES/type/count
  - CPUs per task
  - memory
  - walltime
  - log paths

Do not change experiment semantics while doing this. The first TamIA patch
should only replace site-specific paths/resource requests.

## Expected TamIA run environment variables

After the adaptation above, a TamIA run should look like this:

```bash
export VENV_PATH="$SCRATCH/envs/gs_tamia"
export SCRATCH_ROOT="$SCRATCH/generalization_slope_runs"
export HF_HOME="$SCRATCH/hf_home"
export TORCHINDUCTOR_CACHE_DIR="$SCRATCH/torchinductor_cache"
export WANDB_ENTITY=miladink

mkdir -p "$SCRATCH_ROOT/slurm_logs" "$HF_HOME" "$TORCHINDUCTOR_CACHE_DIR"

DATASET=chemistry-A \
VAL_DATASET=chemistry \
SEEDS=0 \
RUN_SUFFIX=tamia_smoke \
TOTAL_EPOCHS=1 \
bash submit_scieval_seeds.sh
```

The smoke run should be one seed and very short. Only submit a full sweep after
confirming:

- the job starts on an H100 compute node;
- `torch.cuda.is_available()` is true inside the job;
- vLLM initializes;
- the SciKnowEval parquet preparation succeeds;
- checkpoints, `val_outputs/`, Slurm logs, HF cache, and W&B logs go to TamIA
  scratch/project storage rather than `$HOME`;
- no code tries to write to the old Mila paths.

## Model and dataset staging

The default model is `Qwen/Qwen3-8B`. On a cluster with restricted compute-node
internet, stage model files from a login node or with a short download job that
has proxy/network access.

Recommended cache locations:

```bash
export HF_HOME="$SCRATCH/hf_home"
export HF_HUB_CACHE="$HF_HOME/hub"
```

Pre-download if network is available:

```bash
source "$SCRATCH/envs/gs_tamia/bin/activate"
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-8B")
PY
```

If TamIA compute nodes cannot reach Hugging Face or W&B:

- keep `HF_HOME` on shared scratch/project storage populated before training;
- use W&B offline mode for training:
  `export WANDB_MODE=offline`;
- sync W&B later from a node with network:
  `wandb sync /path/to/offline-run-*`.

## Slurm submission notes

This repo currently assumes one GPU per job:

- `trainer.n_gpus_per_node=1`
- `actor_rollout_ref.rollout.tensor_model_parallel_size=1`
- LoRA rank 32 on Qwen3-8B

That is the right first target on TamIA H100 80GB. Do not jump to multi-GPU or
multi-node until the one-GPU smoke run is stable.

If TamIA has 4xH100 nodes and jobs share nodes, keep CPU and memory requests
modest. The current Mila defaults are:

- `--cpus-per-task=6`
- `--mem=48G`
- one GPU
- 48 hour walltime for real runs

For smoke tests use 10-30 minutes. For production, measure actual memory and
elapsed time with:

```bash
sacct -j JOBID --format=JobID,JobName,State,Elapsed,ReqMem,MaxRSS,AllocTRES%60
```

## Experiment bookkeeping still applies

When submitting real sweeps from TamIA, follow the worktree rule in
`AGENTS.md` / `CLAUDE.md`:

- immediately append the new Slurm job IDs to `experiments.md`;
- include the cluster name `TamIA`, dataset, validation dataset, seed(s),
  suffix, and the exact intervention being tested;
- whenever checking `squeue`, `sacct`, or logs, update the corresponding
  `experiments.md` row;
- when a job finishes, move it to the finished section with the terminal state
  and takeaway.

Smoke/probe jobs that do not train a real experiment can stay in `tamia.md` or
the chat; real experiment jobs belong in `experiments.md`.

## First request to Codex on TamIA

After `git pull` on TamIA and starting Codex there, paste this:

```text
Read tamia.md, then inspect the current cluster with only login-node-safe
commands. Patch the launcher so this repo can run on TamIA without hard-coded
Mila paths, using env vars for venv/scratch/log paths and a TamIA Slurm job
script or configurable Slurm wrapper. Do not submit a real training sweep yet;
create and submit only a short diagnostic Slurm probe if the partition/GRES is
clear from sinfo/scontrol. Update tamia.md with what you learn.
```

Then provide Codex the output from the login-node probe section above.
