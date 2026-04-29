#!/usr/bin/env bash
set -euo pipefail

# Convenience launcher for the chemistry shortcut-forensics LoRA guidance TUI.
# Override CKPT_ROOT if running from a machine with a different scratch mount.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CKPT_ROOT="${CKPT_ROOT:-/network/scratch/a/aghajohm/ttrl_runs}"

exec python "${REPO_ROOT}/scripts/lora_guidance_tui.py" \
    --checkpoint base=base \
    --checkpoint "grpo_chemA_vanilla_s0_step1740=${CKPT_ROOT}/GRPO-chemistry_A__val_chemistry-seed0-lr3e-5-temp0.7/global_step_1740" \
    --checkpoint "grpo_chemA_judge_t5_s0_step500=${CKPT_ROOT}/GRPO-chemistry_A__val_chemistry-judgefilter_t5-seed0-lr3e-5-temp0.7/global_step_500" \
    --checkpoint "grpo_chemA_kl0p001_s0_step620=${CKPT_ROOT}/GRPO-chemistry_A__val_chemistry-kl0p001-seed0-lr3e-5-temp0.7/global_step_620" \
    --checkpoint "grpo_chemA_kl0p01_s0_step590=${CKPT_ROOT}/GRPO-chemistry_A__val_chemistry-kl0p01-seed0-lr3e-5-temp0.7/global_step_590" \
    --checkpoint "grpo_chemA_kl0p05_s0_step520=${CKPT_ROOT}/GRPO-chemistry_A__val_chemistry-kl0p05-seed0-lr3e-5-temp0.7/global_step_520" \
    --checkpoint "grpo_chemA_kl0p1_s0_step520=${CKPT_ROOT}/GRPO-chemistry_A__val_chemistry-kl0p1-seed0-lr3e-5-temp0.7/global_step_520" \
    --checkpoint "grpo_chemA_kl0p3_s0_step395=${CKPT_ROOT}/GRPO-chemistry_A__val_chemistry-kl0p3-seed0-lr3e-5-temp0.7/global_step_395" \
    --checkpoint "grpo_chemA_kl0p3_s1_step410=${CKPT_ROOT}/GRPO-chemistry_A__val_chemistry-kl0p3-seed1-lr3e-5-temp0.7/global_step_410" \
    --checkpoint "grpo_chemA_kl1p0_s0_step405=${CKPT_ROOT}/GRPO-chemistry_A__val_chemistry-kl1p0-seed0-lr3e-5-temp0.7/global_step_405" \
    --checkpoint "grpo_chemA_kl1p0_s1_step430=${CKPT_ROOT}/GRPO-chemistry_A__val_chemistry-kl1p0-seed1-lr3e-5-temp0.7/global_step_430" \
    --checkpoint "sft_chemA_v1_ep3_step33=${CKPT_ROOT}/SFT-chemistry_A_qwen3_8b_n8_v1-seed0-lr1e-4/global_step_33" \
    --checkpoint "sft_chemA_v2_ep3_step132=${CKPT_ROOT}/SFT-chemistry_A_qwen3_8b_n8_v2-t0p7v2-seed0-lr1e-4/global_step_132" \
    --checkpoint "sft_chemA_v2_ep10_step440=${CKPT_ROOT}/SFT-chemistry_A_qwen3_8b_n8_v2-ep10-seed0-lr1e-4/global_step_440" \
    --checkpoint "sft_chem_natural_ep10_step450=${CKPT_ROOT}/SFT-chemistry_qwen3_8b_n8_t0p7_v1-seed0-lr1e-4/global_step_450" \
    --checkpoint "grpo_chem_natural_vanilla_s1_step125=${CKPT_ROOT}/GRPO-chemistry-baseline-fix1-seed1-lr3e-5-temp0.7/global_step_125" \
    --dataset chemistry \
    --gammas "${GAMMAS:-0,0.5,1,1.5,2}" \
    "$@"
