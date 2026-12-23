#!/bin/bash
# Start all the workers of one stage at once. NVIDIA MPS lets their small models share the GPU efficiently.
# usage: PY=python ./search.sh STAGE WORKERS TRIALS DIR
cd "$(dirname "$0")"; export CUDA_MPS_PIPE_DIRECTORY=${MPS:-/tmp/bwdf_mps}/pipe CUDA_MPS_LOG_DIRECTORY=${MPS:-/tmp/bwdf_mps}/log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY" "$4"; nvidia-cuda-mps-control -d; sleep 1
for i in $(seq 0 $(($2 - 1))); do ${PY:-python} search.py --stage $1 --worker $i --workers $2 --trials $3 --dir $4 > $4/log_$1_$i.txt 2>&1 & done; wait
echo quit | nvidia-cuda-mps-control; tail -qn 1 $4/log_$1_*.txt
