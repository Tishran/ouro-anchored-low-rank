#!/usr/bin/env bash
set -euo pipefail
results=$1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
work="${OURO_RUNS:-runs}/$(basename "$results")"
export HF_HOME=/tmp/ouro-anchored-low-rank/cache
export CUDA_CACHE_PATH=/tmp/ouro-anchored-low-rank/cuda-cache
export MPLCONFIGDIR=/tmp/ouro-anchored-low-rank/mpl-cache
py="${PYTHON:-python3}"
mkdir -p "$results/pilot"
trap 'echo "$?" > "$results/replication.status"' EXIT
"$py" pilot.py fetch-data
join_pair() {
    local rc=0
    wait "$1" || rc=1
    wait "$2" || rc=1
    return "$rc"
}
# Capture into the final persistent arrays, without a second 15 GiB set of shards.
CUDA_VISIBLE_DEVICES=0 "$py" pilot.py trace --run "$work" > "$results/trace.log" 2>&1
# Point lightweight metadata to durable storage as soon as each stage finishes.
cp "$work/traces.json" "$results/pilot/"
CUDA_VISIBLE_DEVICES=0 "$py" pilot.py fit --run "$work"
cp "$work/weighted/"{fit.json,projection.csv} "$results/pilot/"
for split in validation test; do
    "$py" plot.py "$results/pilot/projection.csv" "$results/pilot/rank-error-$split.png" --split "$split"
done
quality() {
    local gpu=$1 split=$2 pass=$3 label=$4
    CUDA_VISIBLE_DEVICES=$gpu "$py" pilot.py rollout --run "$work" --split "$split" --passes "$pass" --batch-size 8 --label "$label"
    cp "$work/$label.csv" "$work/$label-paired.csv" "$work/$label.json" "$results/pilot/"
}
(quality 0 validation 4 val-pass4 && quality 0 validation 2 val-pass2 && quality 0 test 4 test-pass4) > "$results/quality-0.log" 2>&1 &
a=$!
(quality 1 validation 3 val-pass3 && quality 1 validation 2,3,4 val-pass234) > "$results/quality-1.log" 2>&1 &
b=$!
join_pair "$a" "$b"
for batch in 1 4; do
    contexts=512
    if [[ $batch == 1 ]]; then contexts=512,8192; fi
    label=timing-batch$batch
    CUDA_VISIBLE_DEVICES=0 "$py" pilot.py benchmark --run "$work" --passes 4 --batch-size "$batch" --contexts "$contexts" --label "$label"
    cp "$work/$label.csv" "$work/$label-raw.json" "$results/pilot/"
done
