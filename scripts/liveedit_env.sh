#!/usr/bin/env bash
# Source this file from the LiveEdit repository:
#   source scripts/liveedit_env.sh

_LIVEEDIT_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LIVEEDIT_ROOT="$(cd "${_LIVEEDIT_SCRIPT_DIR}/.." && pwd)"

source /home/duotunwang/miniconda3/etc/profile.d/conda.sh
conda activate liveedit

export CUDA_HOME=/usr/local/cuda
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

export XDG_CACHE_HOME="${LIVEEDIT_ROOT}/.cache/xdg"
export HF_HOME="${LIVEEDIT_ROOT}/.cache/huggingface"
if [[ -z "${HF_TOKEN_PATH:-}" && -s /home/duotunwang/.cache/huggingface/token ]]; then
  export HF_TOKEN_PATH=/home/duotunwang/.cache/huggingface/token
fi
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TORCH_HOME="${LIVEEDIT_ROOT}/.cache/torch"
export PIP_CACHE_DIR="${LIVEEDIT_ROOT}/.cache/pip"
export TMPDIR="${LIVEEDIT_ROOT}/.cache/tmp"
export MAX_JOBS="${MAX_JOBS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

mkdir -p "${XDG_CACHE_HOME}" "${HUGGINGFACE_HUB_CACHE}"   "${TRANSFORMERS_CACHE}" "${TORCH_HOME}" "${PIP_CACHE_DIR}" "${TMPDIR}"

unset _LIVEEDIT_SCRIPT_DIR
