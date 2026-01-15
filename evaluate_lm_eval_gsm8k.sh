#!/usr/bin/env bash
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="4,5,6,7"
# NCCL sane defaults for single-node multi-GPU on AWS
export NCCL_DEBUG=INFO
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=0
export NCCL_SHM_DISABLE=0
export NCCL_P2P_LEVEL=SYS
export TORCH_SYMM_MEM_DISABLE_MULTICAST=1 # This should be needed for vLLM version 0.11.0
# export VLLM_ALLREDUCE_USE_SYMM_MEM=0
# export NCCL_SOCKET_IFNAME=lo


export NCCL_NVLS_ENABLE=0
export VLLM_USE_SYMMETRIC_MEMORY=1
unset NCCL_SOCKET_IFNAME


MODEL="Qwen3-30B-A3B-CPT-r250915"
# MODEL="Qwen3-30B-A3B-Base"
TASK="hrm8k_math_haechan"
# TASK="gsm8k_cot"
FEWSHOT=4
LENGTH=4096

cd /wbl/post-training/lm-evaluation-harness

eval "$(conda shell.bash hook)"
conda activate lm-eval-2

lm_eval \
  --model=vllm \
  --tasks=${TASK} \
  --seed=42 \
  --batch_size=auto \
  --model_args pretrained=../results/${MODEL},trust_remote_code=True,tensor_parallel_size=4,gpu_memory_utilization=0.9,max_length=$((${LENGTH} + 2048)),max_gen_toks=${LENGTH} \
  --gen_kwargs max_gen_toks=${LENGTH},do_sample=False,temperature=0.0 \
  --num_fewshot=${FEWSHOT} \
  --log_samples \
  --output_path ./results/${MODEL}/${TASK}-fewshot${FEWSHOT}-length${LENGTH}/${TASK}-fewshot${FEWSHOT}-length${LENGTH}.json

conda deactivate


