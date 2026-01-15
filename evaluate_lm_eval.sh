#!/usr/bin/env bash
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="4"
# # NCCL sane defaults for single-node multi-GPU on AWS
# # export NCCL_DEBUG=INFO
# # export TORCH_DISTRIBUTED_DEBUG=DETAIL
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=0
# export NCCL_SHM_DISABLE=0
# export NCCL_P2P_LEVEL=SYS
# export TORCH_SYMM_MEM_DISABLE_MULTICAST=1 # This should be needed for vLLM version 0.11.0
# # export VLLM_ALLREDUCE_USE_SYMM_MEM=0
# # export NCCL_SOCKET_IFNAME=lo


# export NCCL_NVLS_ENABLE=0
# export VLLM_USE_SYMMETRIC_MEMORY=1
# unset NCCL_SOCKET_IFNAME

# # Prevent vLLM multi-GPU shutdown deadlock
# export VLLM_WORKER_MULTIPROC_METHOD=spawn
# export NCCL_ASYNC_ERROR_HANDLING=1
# export NCCL_TIMEOUT=1800



TP_SIZE=1

# mkdir /dev/shm
sudo chmod 777 /dev/shm 


if ! command -v lm_eval >/dev/null 2>&1; then
  echo "Error: lm_eval not found in PATH." >&2
  exit 1
fi

if [ $# -lt 1 ]; then
  echo "Usage: bash $(basename "$0") <model_path>" >&2
  exit 1
fi

MODEL_PATH="$1"

echo "[1/2] Running leaderboard_ifeval without thinking..."
lm_eval \
  --model=vllm \
  --tasks=leaderboard_ifeval \
  --seed=42 \
  --batch_size=auto \
  --model_args=pretrained="${MODEL_PATH}",tensor_parallel_size=${TP_SIZE},enable_thinking=False,gpu_memory_utilization=0.8,max_length=22528,max_gen_toks=4096,trust_remote_code=True,disable_cascade_attn=True \
  --gen_kwargs max_gen_toks=4096,do_sample=False,temperature=0.0,presence_penalty=0.0 \
  --confirm_run_unsafe_code \
  --log_samples \
  --apply_chat_template \
  --output_path results/no-think

echo "[2/2] Running leaderboard_ifeval with thinking..."
lm_eval \
  --model=vllm \
  --tasks=leaderboard_ifeval \
  --seed=42 \
  --batch_size=auto \
  --model_args=pretrained="${MODEL_PATH}",tensor_parallel_size=${TP_SIZE},enable_thinking=True,gpu_memory_utilization=0.8,max_length=22528,max_gen_toks=12000,trust_remote_code=True,disable_cascade_attn=True,enforce_eager=True \
  --gen_kwargs max_gen_toks=12000,do_sample=False,temperature=0.0,presence_penalty=0.0 \
  --confirm_run_unsafe_code \
  --log_samples \
  --apply_chat_template \
  --output_path results/think

echo "Done. Results saved to results/no-think and results/think."


# Post-processing: compute format errors for think and no-think outputs
# Extract the model directory name (the parent of "step_xxx/hf" if present, else just the basename)
if [[ "${MODEL_PATH}" == */step_*/* ]]; then
  # Remove trailing slash if present
  TMP_PATH="${MODEL_PATH%/}"
  # Remove "/hf" if present
  TMP_PATH="${TMP_PATH%/hf}"
  # Get parent of step_xxx (the model dir name)
  MODEL_DIR_NAME="$(basename "$(dirname "${TMP_PATH}")")"
else
  MODEL_DIR_NAME="$(basename "${MODEL_PATH%/}")"
fi

echo "Model directory name: ${MODEL_DIR_NAME}"

# Extract step token (e.g., step_1234) from MODEL_PATH if present
STEP_TOKEN=""
if [[ "${MODEL_PATH}" =~ (^|/)(step_[^/]+)($|/) ]]; then
  STEP_TOKEN="${BASH_REMATCH[2]}"
fi

# Build search pattern for results directories (include step token when available)
SEARCH_PATTERN="*${MODEL_DIR_NAME}*"
if [ -n "${STEP_TOKEN:-}" ]; then
  SEARCH_PATTERN="*${MODEL_DIR_NAME}*${STEP_TOKEN}*"
fi

echo "Step token: ${STEP_TOKEN:-<none>}"

# Find directory under results/think containing model dir name (and step token if present)
# Select the directory that best matches MODEL_PATH by comparing path components
THINK_CANDIDATES="$(find results/think -mindepth 1 -maxdepth 5 -type d -name "${SEARCH_PATTERN}")"
if [ -z "${THINK_CANDIDATES}" ]; then
  echo "Error: Could not locate directory under results/think containing '${MODEL_DIR_NAME}'." >&2
  exit 1
fi

# Function to find the best matching directory based on MODEL_PATH
find_best_match() {
  local candidates="$1"
  local model_path="$2"
  local best_dir=""
  local max_score=0
  
  # Extract path components from MODEL_PATH (replace / with __ for comparison)
  local model_components="$(echo "${model_path}" | sed 's|/|__|g')"
  
  while IFS= read -r candidate; do
    if [ -z "${candidate}" ]; then continue; fi
    
    # Count how many MODEL_PATH components appear in the candidate directory name
    local score=0
    local dir_name="$(basename "${candidate}")"
    
    # Split model_components by __ and count matches
    IFS='__' read -ra ADDR <<< "${model_components}"
    for component in "${ADDR[@]}"; do
      if [ -n "${component}" ] && [[ "${dir_name}" == *"${component}"* ]]; then
        ((score++))
      fi
    done
    
    if [ "${score}" -gt "${max_score}" ]; then
      max_score="${score}"
      best_dir="${candidate}"
    fi
  done <<< "${candidates}"
  
  echo "${best_dir}"
}

THINK_DIR="$(find_best_match "${THINK_CANDIDATES}" "${MODEL_PATH}")"
if [ -z "${THINK_DIR}" ]; then
  echo "Error: Could not select best matching directory under results/think." >&2
  exit 1
fi
# MODEL_PATH=/wbl/post-training/results/sft_qwen3-30b-a3b-cpt_lr2e-4_stripped/step_13040/hf
# MODEL_DIR_NAME=sft_qwen3-30b-a3b-cpt_lr2e-4_stripped
# THINK_DIR=results/think/__wbl__post-training__results__sft_qwen3-30b-a3b-cpt_lr2e-4_stripped__step_13040__hf

# Prepare a log file inside THINK_DIR for selected post-processing outputs
LOG_FILE="${THINK_DIR}/postprocess.log"
touch "${LOG_FILE}"
echo "==== postprocess $(date -u +%Y-%m-%dT%H:%M:%SZ) ====" | tee -a "${LOG_FILE}"
echo "MODEL_PATH: ${MODEL_PATH}" | tee -a "${LOG_FILE}"
echo "MODEL_DIR_NAME: ${MODEL_DIR_NAME}" | tee -a "${LOG_FILE}"
echo "THINK_DIR: ${THINK_DIR}" | tee -a "${LOG_FILE}"
echo "STEP_TOKEN: ${STEP_TOKEN:-<none>}" | tee -a "${LOG_FILE}"

# Find samples* file within the think directory
THINK_FILE="$(find "${THINK_DIR}" -type f -name "samples*" | head -n 1)"
if [ -z "${THINK_FILE}" ]; then
  echo "Error: Could not find a 'samples*' file in ${THINK_DIR}." >&2
  exit 1
fi

echo "[post] Running format check (think): ${THINK_FILE}" | tee -a "${LOG_FILE}"
GROUPED_THINK_FILE="${THINK_DIR}/invalid_grouped_think.txt"
python ../tools/compute_format_error.py "${THINK_FILE}" --mode think --grouped_output "${GROUPED_THINK_FILE}" 2>&1 | tee -a "${LOG_FILE}"
# echo "[post] Grouped invalid samples (think): ${GROUPED_THINK_FILE}" | tee -a "${LOG_FILE}"

# Find directory under results/no-think containing model dir name (and step token if present)
NO_THINK_CANDIDATES="$(find results/no-think -mindepth 1 -maxdepth 5 -type d -name "${SEARCH_PATTERN}")"
if [ -z "${NO_THINK_CANDIDATES}" ]; then
  echo "Error: Could not locate directory under results/no-think containing '${MODEL_DIR_NAME}'." >&2
  exit 1
fi

NO_THINK_DIR="$(find_best_match "${NO_THINK_CANDIDATES}" "${MODEL_PATH}")"
if [ -z "${NO_THINK_DIR}" ]; then
  echo "Error: Could not select best matching directory under results/no-think." >&2
  exit 1
fi
# NO_THINK_DIR=results/no-think/__wbl__post-training__results__sft_qwen3-30b-a3b-cpt_lr2e-4_stripped__step_13040__hf

# Find samples* file within the no-think directory
NO_THINK_FILE="$(find "${NO_THINK_DIR}" -type f -name "samples*" | head -n 1)"
if [ -z "${NO_THINK_FILE}" ]; then
  echo "Error: Could not find a 'samples*' file in ${NO_THINK_DIR}." >&2
  exit 1
fi

echo "[post] Running format check (no-think): ${NO_THINK_FILE}" | tee -a "${LOG_FILE}"
GROUPED_NO_THINK_FILE="${THINK_DIR}/invalid_grouped_no-think.txt"
python ../tools/compute_format_error.py "${NO_THINK_FILE}" --mode no-think --grouped_output "${GROUPED_NO_THINK_FILE}" 2>&1 | tee -a "${LOG_FILE}"
# echo "[post] Grouped invalid samples (no-think): ${GROUPED_NO_THINK_FILE}" | tee -a "${LOG_FILE}"

# Extract and print averaged strict accuracies from results JSON
# Find results* JSON in THINK_DIR
THINK_RESULTS_FILE="$(find "${THINK_DIR}" -maxdepth 1 -type f -name "results*" | head -n 1)"
if [ -z "${THINK_RESULTS_FILE}" ]; then
  echo "Error: Could not find a 'results*' file in ${THINK_DIR}." >&2
  exit 1
fi

# Find results* JSON in NO_THINK_DIR
NO_THINK_RESULTS_FILE="$(find "${NO_THINK_DIR}" -maxdepth 1 -type f -name "results*" | head -n 1)"
if [ -z "${NO_THINK_RESULTS_FILE}" ]; then
  echo "Error: Could not find a 'results*' file in ${NO_THINK_DIR}." >&2
  exit 1
fi

# Compute averages using Python (avoids requiring jq)
THINK_AVG=$(python - "${THINK_RESULTS_FILE}" <<'PY'
import json, sys
path = sys.argv[1]
with open(path, 'r') as f:
    d = json.load(f)
m = d["results"]["leaderboard_ifeval"]
a = float(m["prompt_level_strict_acc,strip-post-think-suffix-then-take-first"])  # mean
b = float(m["inst_level_strict_acc,strip-post-think-suffix-then-take-first"])    # aggregated
print((a + b) / 2)
PY
)

NO_THINK_AVG=$(python - "${NO_THINK_RESULTS_FILE}" <<'PY'
import json, sys
path = sys.argv[1]
with open(path, 'r') as f:
    d = json.load(f)
m = d["results"]["leaderboard_ifeval"]
a = float(m["prompt_level_strict_acc,strip-post-think-suffix-then-take-first"])  # mean
b = float(m["inst_level_strict_acc,strip-post-think-suffix-then-take-first"])    # aggregated
print((a + b) / 2)
PY
)

echo "think strict-avg: ${THINK_AVG}" | tee -a "${LOG_FILE}"
echo "no-think strict-avg: ${NO_THINK_AVG}" | tee -a "${LOG_FILE}"


