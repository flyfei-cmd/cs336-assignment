#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-help}"

TOKENIZER_DIR="cs336_basics/tinyStory_trained_tokenizers"
DATA_DIR="cs336_basics/data"
TOKEN_DIR="data_tokens/tinystories"

VOCAB_SIZE=10000
CONTEXT_LENGTH=256
D_MODEL=512
D_FF=1344
NUM_LAYERS=4
NUM_HEADS=16
ROPE_THETA=10000

# Low-resource setting recommended for CPU / Apple Silicon:
# 32 * 5000 * 256 = 40,960,000 tokens.
LOW_RESOURCE_BATCH_SIZE=32
LOW_RESOURCE_STEPS=5000
WARMUP_STEPS=500

# Short sweeps are for choosing candidates before spending time on full 5000-step runs.
LR_SWEEP_STEPS="${LR_SWEEP_STEPS:-1000}"
BATCH_SWEEP_STEPS="${BATCH_SWEEP_STEPS:-1000}"
BEST_LR="${BEST_LR:-3e-3}"

DEVICE="${DEVICE:-mps}"
COMPILE_ARGS=(--compile --compile-backend aot_eager)

COMMON_MODEL_ARGS=(
  --device "${DEVICE}"
  --vocab-size "${VOCAB_SIZE}"
  --context-length "${CONTEXT_LENGTH}"
  --d-model "${D_MODEL}"
  --d-ff "${D_FF}"
  --num-layers "${NUM_LAYERS}"
  --num-heads "${NUM_HEADS}"
  --rope-theta "${ROPE_THETA}"
  --data-dtype uint16
  "${COMPILE_ARGS[@]}"
)

COMMON_OPT_ARGS=(
  --min-lr 3e-5
  --warmup-steps "${WARMUP_STEPS}"
  --weight-decay 0.01
  --beta1 0.9
  --beta2 0.95
  --eval-interval 100
  --eval-batches 20
  --checkpoint-interval 1000
  --seed 0
)

usage() {
  cat <<EOF
Usage:
  ./scripts/run_tinystories_7_2.sh tokenize
  ./scripts/run_tinystories_7_2.sh profile-tokenize
  ./scripts/run_tinystories_7_2.sh smoke
  ./scripts/run_tinystories_7_2.sh overfit
  ./scripts/run_tinystories_7_2.sh lr-sweep
  BEST_LR=3e-3 ./scripts/run_tinystories_7_2.sh final
  BEST_LR=3e-3 ./scripts/run_tinystories_7_2.sh batch-sweep

M3/MPS defaults:
  device              ${DEVICE}
  batch size          ${LOW_RESOURCE_BATCH_SIZE}
  context length      ${CONTEXT_LENGTH}
  full steps          ${LOW_RESOURCE_STEPS}
  full tokens         $((LOW_RESOURCE_BATCH_SIZE * LOW_RESOURCE_STEPS * CONTEXT_LENGTH))
  compile             torch.compile(..., backend="aot_eager")

Notes:
  - This script intentionally does not call torch.set_float32_matmul_precision('high').
  - lr-sweep and batch-sweep are short by default. Override with:
      LR_SWEEP_STEPS=2000 ./scripts/run_tinystories_7_2.sh lr-sweep
      BATCH_SWEEP_STEPS=2000 ./scripts/run_tinystories_7_2.sh batch-sweep
EOF
}

tokenize() {
  mkdir -p "${TOKEN_DIR}"

  if [[ ! -f "${TOKEN_DIR}/train.bin" ]]; then
    uv run python tokenize_dataset.py \
      --input "${DATA_DIR}/TinyStoriesV2-GPT4-train.txt" \
      --output "${TOKEN_DIR}/train.bin" \
      --vocab "${TOKENIZER_DIR}/vocab.json" \
      --merges "${TOKENIZER_DIR}/merges.json"
  fi

  if [[ ! -f "${TOKEN_DIR}/valid.bin" ]]; then
    uv run python tokenize_dataset.py \
      --input "${DATA_DIR}/TinyStoriesV2-GPT4-valid.txt" \
      --output "${TOKEN_DIR}/valid.bin" \
      --vocab "${TOKENIZER_DIR}/vocab.json" \
      --merges "${TOKENIZER_DIR}/merges.json"
  fi
}

train_run() {
  local run_name="$1"
  local batch_size="$2"
  local num_steps="$3"
  local lr="$4"

  uv run python train_lm.py \
    --run-name "${run_name}" \
    --train-data "${TOKEN_DIR}/train.bin" \
    --val-data "${TOKEN_DIR}/valid.bin" \
    "${COMMON_MODEL_ARGS[@]}" \
    "${COMMON_OPT_ARGS[@]}" \
    --batch-size "${batch_size}" \
    --num-steps "${num_steps}" \
    --lr "${lr}"
}

case "${MODE}" in
  tokenize)
    tokenize
    ;;

  profile-tokenize)
    uv run python profile_tokenization.py \
      --input "${DATA_DIR}/TinyStoriesV2-GPT4-train.txt" \
      --vocab "${TOKENIZER_DIR}/vocab.json" \
      --merges "${TOKENIZER_DIR}/merges.json" \
      --max-bytes 1000000 \
      --mode iterable-lines \
      --limit 25
    ;;

  smoke)
    tokenize
    train_run "tinystories_m3_smoke" 4 20 3e-4
    ;;

  overfit)
    tokenize
    uv run python debug_overfit.py \
      --train-data "${TOKEN_DIR}/train.bin" \
      --data-dtype uint16 \
      --device "${DEVICE}" \
      --vocab-size "${VOCAB_SIZE}" \
      --context-length 128 \
      --d-model 256 \
      --d-ff 704 \
      --num-layers 2 \
      --num-heads 8 \
      --rope-theta "${ROPE_THETA}" \
      --batch-size 4 \
      --num-steps 200 \
      --lr 1e-3 \
      --log-interval 10 \
      --inspect-shapes \
      --seed 0
    ;;

  lr-sweep)
    tokenize
    for lr in 1e-4 3e-4 1e-3 3e-3 1e-2; do
      train_run "tinystories_m3_lr_${lr}_${LR_SWEEP_STEPS}steps" \
        "${LOW_RESOURCE_BATCH_SIZE}" \
        "${LR_SWEEP_STEPS}" \
        "${lr}"
    done
    ;;

  final)
    tokenize
    train_run "tinystories_m3_final_lr_${BEST_LR}" \
      "${LOW_RESOURCE_BATCH_SIZE}" \
      "${LOW_RESOURCE_STEPS}" \
      "${BEST_LR}"
    ;;

  batch-sweep)
    tokenize
    for batch_size in 1 8 32 64 128; do
      train_run "tinystories_m3_bs_${batch_size}_${BATCH_SWEEP_STEPS}steps" \
        "${batch_size}" \
        "${BATCH_SWEEP_STEPS}" \
        "${BEST_LR}"
    done
    ;;

  help|--help|-h)
    usage
    ;;

  *)
    usage
    echo "Unknown mode: ${MODE}" >&2
    exit 2
    ;;
esac
