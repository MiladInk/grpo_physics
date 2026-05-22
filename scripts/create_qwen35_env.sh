#!/bin/bash
# Create a standalone Qwen3.5 runtime env without mutating the standard GRPO env.
#
# This is a fresh install: packages are installed directly into QWEN35_ENV_PATH.
# The current gs_vllm017 env is used only to generate a pinned package list.

set -euo pipefail

BASE_ENV=${BASE_ENV:-/home/mila/a/aghajohm/scratch/envs/gs_vllm017}
QWEN35_ENV_PATH=${QWEN35_ENV_PATH:-/home/mila/a/aghajohm/scratch/envs/gs_qwen35_tf59}
TRANSFORMERS_VERSION=${TRANSFORMERS_VERSION:-5.9.0}
PYTHON_BIN=${PYTHON_BIN:-/home/mila/a/aghajohm/.local/share/uv/python/cpython-3.12.9-linux-x86_64-gnu/bin/python3.12}
INSTALL_FLASH_ATTN=${INSTALL_FLASH_ATTN:-auto}
ENV_DIR="$(dirname "$QWEN35_ENV_PATH")"
REQ="${QWEN35_ENV_PATH}.base-requirements.txt"
REQ_NO_FLASH="${QWEN35_ENV_PATH}.base-no-flashattn-requirements.txt"
CONSTRAINTS="${QWEN35_ENV_PATH}.constraints.txt"

if [ -e "$QWEN35_ENV_PATH" ]; then
    echo "[error] env already exists: $QWEN35_ENV_PATH" >&2
    echo "Set QWEN35_ENV_PATH to a new path, or remove the old env manually." >&2
    exit 1
fi
if [ ! -x "$BASE_ENV/bin/python" ]; then
    echo "[error] base env python not found: $BASE_ENV/bin/python" >&2
    exit 1
fi

mkdir -p "$ENV_DIR"
"$BASE_ENV/bin/python" -m pip freeze --all \
    | grep -v '^transformers==' \
    | grep -v '^huggingface-hub==' \
    | grep -v '^-e ' \
    > "$REQ"
grep -v '^flash_attn==' "$REQ" > "$REQ_NO_FLASH"

# Keep vLLM/verl-sensitive packages pinned while installing Transformers 5.x.
cat > "$CONSTRAINTS" <<'EOF'
numpy==2.1.0
packaging==25.0
fsspec==2025.10.0
setuptools==80.10.2
EOF

uv venv --python "$PYTHON_BIN" "$QWEN35_ENV_PATH"

# Install Torch first so packages with undeclared Torch build-time imports do
# not fail immediately. The rest of the current package set is installed
# directly into this env with exact pins.
uv pip install --python "$QWEN35_ENV_PATH/bin/python" \
    "torch==2.10.0" "torchaudio==2.10.0" "torchvision==0.25.0"
uv pip install --python "$QWEN35_ENV_PATH/bin/python" --no-deps -r "$REQ_NO_FLASH"

install_flash_attn() {
    uv pip install --python "$QWEN35_ENV_PATH/bin/python" --no-build-isolation --no-deps "flash-attn==2.8.3"
}

case "$INSTALL_FLASH_ATTN" in
    1|True|true|yes|YES)
        install_flash_attn
        ;;
    auto|"")
        if command -v nvcc >/dev/null 2>&1 || [ -n "${CUDA_HOME:-}" ]; then
            if ! install_flash_attn; then
                echo "[warn] flash-attn build failed; continuing without it. Set INSTALL_FLASH_ATTN=True to require it." >&2
            fi
        else
            echo "[warn] nvcc/CUDA_HOME not available; skipping flash-attn. Set INSTALL_FLASH_ATTN=True on a CUDA-devel node to require it." >&2
        fi
        ;;
    0|False|false|no|NO)
        ;;
    *)
        echo "[error] INSTALL_FLASH_ATTN must be true, false, or auto; got '$INSTALL_FLASH_ATTN'" >&2
        exit 1
        ;;
esac

uv pip install --python "$QWEN35_ENV_PATH/bin/python" \
    -e /home/mila/a/aghajohm/repos/generalization_slope_different_order --no-deps
uv pip install --python "$QWEN35_ENV_PATH/bin/python" \
    --constraint "$CONSTRAINTS" "transformers==$TRANSFORMERS_VERSION"

"$QWEN35_ENV_PATH/bin/python" - <<'PY'
import importlib.metadata as meta
from transformers import Qwen3_5ForConditionalGeneration

for pkg in ["transformers", "huggingface-hub", "tokenizers", "numpy", "packaging", "fsspec", "setuptools", "torch", "vllm", "verl"]:
    print(f"{pkg}=={meta.version(pkg)}")
try:
    print(f"flash_attn=={meta.version('flash_attn')}")
except meta.PackageNotFoundError:
    print("flash_attn=MISSING")
print(f"qwen3_5_class={Qwen3_5ForConditionalGeneration.__module__}.Qwen3_5ForConditionalGeneration")
PY

echo "[ok] created standalone Qwen3.5 env: $QWEN35_ENV_PATH"
