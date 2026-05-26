#!/usr/bin/env bash
set -euo pipefail

ENV_PATH="${ENV_PATH:-/home/mila/a/aghajohm/scratch/envs/qwen35_clean}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

[ ! -e "$ENV_PATH" ] || { echo "env exists: $ENV_PATH" >&2; exit 1; }

module load cudatoolkit/12.6.0
uv venv --python "$PYTHON_VERSION" "$ENV_PATH"
PY="$ENV_PATH/bin/python"

uv pip install --python "$PY" -U pip setuptools wheel packaging psutil ninja
uv pip install --python "$PY" vllm --torch-backend=cu126
CU13_LIB="$("$PY" -c 'import pathlib, sysconfig; print(pathlib.Path(sysconfig.get_paths()["purelib"]) / "nvidia" / "cu13" / "lib")')"
export LD_LIBRARY_PATH="$CU13_LIB:${LD_LIBRARY_PATH:-}"
uv pip install --python "$PY" transformers==5.9.0
FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-80}" \
MAX_JOBS="${MAX_JOBS:-4}" NVCC_THREADS="${NVCC_THREADS:-1}" \
    uv pip install --python "$PY" --no-build-isolation flash-attn
uv pip install --python "$PY" -e "$PROJECT_ROOT[math]" qwen-vl-utils liger-kernel
uv pip install --python "$PY" "numpy>=2,<2.3" "cuda-python<13,>=12.9" "cuda-bindings<13,>=12.9.4" "nvidia-cuda-runtime<14,>=13"
uv pip check --python "$PY"

"$PY" - <<'PY'
import flash_attn, torch, transformers, vllm, vllm._C
from flash_attn import flash_attn_func
from vllm.config import LoRAConfig

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("vllm", vllm.__version__)
print("transformers", transformers.__version__)
print("flash_attn", flash_attn.__version__)
if torch.cuda.is_available():
    q = torch.randn(1, 8, 4, 64, device="cuda", dtype=torch.bfloat16)
    out = flash_attn_func(q, q, q, dropout_p=0.0, causal=True)
    torch.cuda.synchronize()
    print("flash_attn_cuda", tuple(out.shape), out.dtype)
else:
    print("flash_attn_cuda skipped: no CUDA device visible")
PY
