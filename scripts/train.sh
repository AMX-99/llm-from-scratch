#!/bin/bash
# =============================================================================
# scripts/train.sh
# ================
# Launch training: single GPU or multi-GPU DDP.
#
# Usage:
#   bash scripts/train.sh                          # single GPU, single_gpu.json
#   bash scripts/train.sh --gpus 2                 # 2-GPU DDP, multi_gpu.json
#   bash scripts/train.sh --resume auto            # resume from latest checkpoint
#   bash scripts/train.sh --config configs/debug.json  # custom config
#   bash scripts/train.sh --gpus 2 --resume auto   # multi-GPU + resume
# =============================================================================

set -euo pipefail

# ── Defaults ──────────────────────────────────────────────────────────────────
N_GPUS=1
CONFIG=""
RESUME=""

# ── Parse args ────────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpus)    N_GPUS="$2";  shift 2 ;;
        --config)  CONFIG="$2";  shift 2 ;;
        --resume)  RESUME="$2";  shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# Auto-select config based on GPU count if not specified
if [ -z "$CONFIG" ]; then
    if [ "$N_GPUS" -gt 1 ]; then
        CONFIG="configs/multi_gpu.json"
    else
        CONFIG="configs/single_gpu.json"
    fi
fi

# ── Environment ───────────────────────────────────────────────────────────────
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128

# Multi-GPU NCCL settings
if [ "$N_GPUS" -gt 1 ]; then
    export NCCL_DEBUG=WARN
    export NCCL_IB_DISABLE=1
fi

# ── Build command ─────────────────────────────────────────────────────────────
RESUME_FLAG=""
[ -n "$RESUME" ] && RESUME_FLAG="--resume $RESUME"

echo "╔══════════════════════════════════════════════════════╗"
printf "║  GPUs: %-2d  Config: %-35s ║\n" "$N_GPUS" "$(basename $CONFIG)"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

mkdir -p logs checkpoints

if [ "$N_GPUS" -gt 1 ]; then
    torchrun \
        --nproc_per_node="$N_GPUS" \
        --rdzv_backend=c10d \
        --rdzv_endpoint=localhost:29500 \
        training/train.py \
        --config "$CONFIG" \
        $RESUME_FLAG
else
    python training/train.py \
        --config "$CONFIG" \
        $RESUME_FLAG
fi
