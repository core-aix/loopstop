#!/bin/bash
# Shared shell for the run scripts of the Qwen3.5 families. Source it from a script run
# on a machine with one GPU of at least 80 GB (both models share it) and vLLM installed.
#
# Three variables replace the paths of the machines the experiments ran on:
#   LOOP_ROOT  the root of this repository (holds harness/ and scripts/)
#   MODELS     the folder holding Qwen3.5-9B and Qwen3.5-4B (Hugging Face layout)
#   VENV       the virtual environment with vLLM (default $LOOP_ROOT/.venv)
# LOGDIR is set by each run script (default results/logs/<family>/), and LOOP_ROWS, when set,
# sends the rows elsewhere than results/loops/. If the driver is older than the CUDA build of the
# vLLM wheel, put NVIDIA's forward-compatibility user-mode driver first on
# LD_LIBRARY_PATH before sourcing this file.

export ROOT=${LOOP_ROOT:?set LOOP_ROOT to the root of the repository}
export MODELS=${MODELS:?set MODELS to the folder holding Qwen3.5-9B and Qwen3.5-4B}
source ${VENV:-$ROOT/.venv}/bin/activate
export HF_HOME=$MODELS/hf-cache
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-WARNING}
export PYTHONUNBUFFERED=1
# Without a CUDA compiler on the machine, FlashInfer's sampler cannot compile itself at
# start, so vLLM samples with PyTorch instead.
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_DISABLE_VERSION_CHECK=1
mkdir -p ${LOGDIR:?set LOGDIR}
echo "logs go to $LOGDIR; the rows go to ${LOOP_ROWS:-$ROOT/results/loops}/<family folder>/<scenario>/"

# start_server GPU PORT MODELDIR SERVED_NAME MEM_FRACTION MAX_LEN
start_server() {
  local gpu=$1 port=$2 model=$3 name=$4 mem=$5 maxlen=$6
  CUDA_VISIBLE_DEVICES=$gpu vllm serve $model --port $port --host 127.0.0.1 \
    --served-model-name $name --gpu-memory-utilization $mem \
    --max-model-len $maxlen --max-num-seqs ${MAX_SEQS:-192} --dtype bfloat16 \
    --reasoning-parser qwen3 --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    > $LOGDIR/vllm-$name-gpu$gpu.log 2>&1 &
  echo $! >> $LOGDIR/server.pids
  disown $!
}

# start_both_models: the 9B at port 8000 and the 4B at port 8100 on the same GPU, the
# 9B first at the larger share, the 4B once the 9B answers (two servers starting at once
# race for the memory budget). vLLM refuses to start when the free memory is below its
# utilization share of the whole GPU, so the shares are 0.55 and 0.30.
start_both_models() {
  start_server 0 8000 $MODELS/Qwen3.5-9B qwen3.5:9b 0.55 ${MAXLEN:-16384}
  wait_ports 8000 || return 1
  start_server 0 8100 $MODELS/Qwen3.5-4B qwen3.5:4b 0.30 ${MAXLEN:-16384}
  wait_ports 8100
}

# wait_ports PORT...   waits until every port answers /v1/models, up to 30 min
wait_ports() {
  local deadline=$((SECONDS + 1800))
  for port in "$@"; do
    until curl -s -m 5 http://127.0.0.1:$port/v1/models > /dev/null; do
      if (( SECONDS > deadline )); then echo "server on $port never came up"; return 1; fi
      sleep 10
    done
    echo "port $port ready at ${SECONDS}s"
  done
}

# gpu_monitor: append a utilization and memory sample for the GPU to $LOGDIR/gpu.csv
# every 2 s, so the record shows how busy the machine was.
gpu_monitor() {
  ( while true; do
      nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw,power.limit --format=csv,noheader,nounits >> $LOGDIR/gpu.csv 2>/dev/null
      sleep 2
    done ) &
  echo $! >> $LOGDIR/server.pids
  disown $!
}

stop_servers() {
  if [ -f $LOGDIR/server.pids ]; then
    kill $(cat $LOGDIR/server.pids) 2>/dev/null; sleep 5
    kill -9 $(cat $LOGDIR/server.pids) 2>/dev/null
  fi
}
