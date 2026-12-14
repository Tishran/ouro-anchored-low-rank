#!/usr/bin/env bash
set -euo pipefail
results=$1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export HF_HOME=/tmp/ouro-anchored-low-rank/cache
export CUDA_CACHE_PATH=/tmp/ouro-anchored-low-rank/cuda-cache
export MPLCONFIGDIR=/tmp/ouro-anchored-low-rank/mpl-cache
work="${OURO_RUNS:-runs}/$(basename "$results")"
out="$results/method"
py="${PYTHON:-python3}"
mkdir -p "$out"
trap 'echo "$?" > "$results/method.status"' EXIT
while [[ ! -f "$results/replication.status" ]]; do
    state=$(ps -p "$(cat "$results/replication.pid")" -o stat= || true)
    [[ -n "$state" && "$state" != *Z* ]] || exit 1
    sleep 10
done
[[ $(cat "$results/replication.status") == 0 ]]
(CUDA_VISIBLE_DEVICES=0 "$py" method_subspace.py "$work" "$out" --parity 0) > "$results/method-0.log" 2>&1 &
a=$!
(CUDA_VISIBLE_DEVICES=1 "$py" method_loops.py "$work" "$out" && CUDA_VISIBLE_DEVICES=1 "$py" method_subspace.py "$work" "$out" --parity 1) > "$results/method-1.log" 2>&1 &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
exit "$rc"
