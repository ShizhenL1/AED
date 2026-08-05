#!/usr/bin/env bash
set -euo pipefail

: "${STUDENT_MODEL:?Set STUDENT_MODEL to the student base model path.}"
: "${TEACHER_MODEL:?Set TEACHER_MODEL to the teacher base model path.}"
: "${TRAIN_DATA:?Set TRAIN_DATA to the training JSON/JSONL file.}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the checkpoint directory.}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
LAMBDA_ENTROPY_MODE="${LAMBDA_ENTROPY_MODE:-full}"
LR="${LR:-5e-6}"
MINI_BATCH_SIZE="${MINI_BATCH_SIZE:-16}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-2}"
NUM_EPOCHS="${NUM_EPOCHS:-3}"
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.15}"
NUM_PROCESSES="${NUM_PROCESSES:-$(echo "${CUDA_VISIBLE_DEVICES}" | awk -F, '{print NF}')}"
RUN_NAME="${RUN_NAME:-AED-kd-${LAMBDA_ENTROPY_MODE}-lr${LR}}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-768}"
VLLM_MAX_MODEL_LENGTH="${VLLM_MAX_MODEL_LENGTH:-1024}"
DUMP_DEBUG_STAGES="${DUMP_DEBUG_STAGES:-False}"

CACHE_ROOT="${CACHE_ROOT:-${OUTPUT_DIR}/../cache}"
mkdir -p "$OUTPUT_DIR" "$CACHE_ROOT"
export XDG_CACHE_HOME="$CACHE_ROOT"
export HF_HOME="${HF_HOME:-$CACHE_ROOT/huggingface}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$CACHE_ROOT/vllm}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_ROOT/triton}"
export VLLM_DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1

MODE_ARGS=(--lambda_entropy_mode "$LAMBDA_ENTROPY_MODE")
case "$LAMBDA_ENTROPY_MODE" in
  topk)
    MODE_ARGS+=(--teacher_topk "${TEACHER_TOPK:-256}")
    ;;
  full)
    ;;
  *)
    echo "LAMBDA_ENTROPY_MODE must be topk or full, got: $LAMBDA_ENTROPY_MODE" >&2
    exit 2
    ;;
esac

CMD=(
  accelerate launch --num_processes "$NUM_PROCESSES" -m AED_kd
  --model_name_or_path "$STUDENT_MODEL" --teacher_model_path "$TEACHER_MODEL"
  --dataset_train_path "$TRAIN_DATA" --dataset_type "${DATASET_TYPE:-dolly}"
  --output_dir "$OUTPUT_DIR" --project_name "${PROJECT_NAME:-AED-kd}"
  --learning_rate "$LR" --num_train_epochs "$NUM_EPOCHS"
  --per_device_train_batch_size "$MINI_BATCH_SIZE" --gradient_accumulation_steps "$GRAD_ACCUM_STEPS"
  --gradient_checkpointing False --lr_scheduler_type cosine --logging_steps 1
  --eval_strategy no --save_strategy epoch --load_best_model_at_end False
  --max_completion_length "${MAX_COMPLETION_LENGTH:-256}"
  --max_prompt_length "$MAX_PROMPT_LENGTH" --vllm_max_model_length "$VLLM_MAX_MODEL_LENGTH"
  --use_fixed_lambda False --num_generations "$NUM_GENERATIONS"
  --use_vllm True --vllm_mode colocate --vllm_gpu_memory_utilization "$VLLM_GPU_MEMORY_UTILIZATION" --vllm_tensor_parallel_size 1
  --distill_temperature 1.0 --temperature 1.0 --top_p 1.0 --bf16 True
  --dump_debug_stages "$DUMP_DEBUG_STAGES" --report_to "${REPORT_TO:-swanlab}" --run_name "$RUN_NAME"
)
CMD+=("${MODE_ARGS[@]}")

printf 'AED_KD_LAMBDA: lambda_t=1-H_t/log(K); entropy_mode=%s\n' "$LAMBDA_ENTROPY_MODE"
printf '%q ' "${CMD[@]}" | tee "$OUTPUT_DIR/command.txt"
printf '\n' | tee -a "$OUTPUT_DIR/command.txt"
"${CMD[@]}" 2>&1 | tee "$OUTPUT_DIR/train.log"
