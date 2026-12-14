# Ouro anchored low-rank projection pilot

The experiment compares dense gate/up projections, anchor-only reuse, direct low rank, and anchored low rank. Every quality arm executes all four Ouro passes and uses fourth-pass logits. The first pass is dense. Prefill uses native dense projections. During cached decoding, each anchor is local to one forward call and one physical layer, with batch rows preserved across passes. Native attention, the KV cache, SwiGLU, and the down projection still run on the resulting hidden states.

The default fit minimizes squared gate/up projection error with the same objective for direct inputs and first-pass-relative deltas. It uses uncentered FP32 moments and a shared basis per physical layer across passes 2–4. A PCA fit is available as a diagnostic. The fit reports the effective rank when the calibration support is smaller than the requested rank. Projection metrics replay held-out dense states in FP32, while rollout metrics measure error propagation through separately updated caches using the deployment dtype.

## Recorded results

The original pilot and its replication gave the same pass-four held-out perplexities. Dense Ouro scored **9.62**, anchor-only reuse scored **18.00**, and the best anchored correction scored **31.76**. Lower is better. The replication measured **3.0–4.4% higher** decode latency for the hook-based anchored implementation across the tested ranks and workloads.

- [Pilot and method-note summary](experiments/ouro-pilot/summary.md), [held-out perplexity and logit metrics](experiments/ouro-pilot/pilot/test-pass4.csv), and [held-out rank–error plot](experiments/ouro-pilot/pilot/rank-error-test.png).
- [Subspace fitting comparisons](experiments/ouro-pilot/method/site-medians.csv), [solver comparison plot](experiments/ouro-pilot/method/projection-methods.png), and [four-, five-, and six-pass perplexity](experiments/ouro-pilot/method/depth-summary.csv).
- [Matched in-forward PyTorch benchmark and timing plot](experiments/ouro-pilot/forward/summary.md).

## Run the experiment

```bash
cd ouro-anchored-low-rank
export PYTHONDONTWRITEBYTECODE=1
PY=python3
# From an environment with PyTorch, Transformers, PyArrow, NumPy and Matplotlib installed:
"$PY" -c 'from huggingface_hub import snapshot_download; snapshot_download("ByteDance/Ouro-1.4B", revision="574fa66cb8bf5abdc979642d01cf2b79b16bfab1", local_dir="/tmp/Ouro-1.4B")'

"$PY" pilot.py fetch-data
"$PY" check.py --model /tmp/Ouro-1.4B

"$PY" pilot.py trace --run runs/pilot
"$PY" pilot.py fit --run runs/pilot
"$PY" pilot.py rollout --run runs/pilot --split validation --passes 4 --label val-pass4
"$PY" pilot.py rollout --run runs/pilot --split validation --passes 2 --label val-pass2
"$PY" pilot.py rollout --run runs/pilot --split validation --passes 3 --label val-pass3
"$PY" pilot.py rollout --run runs/pilot --split validation --passes 2,3,4 --label val-all
```

The checkpoint and WikiText-2 live under `/tmp`. Traces, prompt IDs and factors live under `runs/<run>/`. The replication driver also writes metrics and plots to the persistent results folder. Use a fresh run directory for each trace collection.

The reference environment used PyTorch 2.10, Transformers 4.57.1 and PyArrow 21. The model loader checks the local weights, code and tokenizer against the files in the proposal's pinned revision. The data downloader uses the public Hugging Face Hub and verifies each split by SHA-256. The three WikiText-2 parquet files total about 7.7 MB. Each prompt and continuation is drawn from one article in the corresponding official split. The default trace writes about 15 GiB of file-backed FP32 arrays. CUDA memory depends on dtype, context length, layer schedule, and batch size.

For a quick functional run, use `trace --run runs/quick --layers 0,23 --calibration 3 --validation 1 --test 1 --context 32 --steps 4`, followed by `fit --run runs/quick --ranks 2,4` and `rollout --run runs/quick --ranks 2,4`. For PCA, use `fit --objective pca --fit-name pca` and pass the same `--fit-name` to rollout. Use `fit --fit-passes 4 --fit-name weighted-pass4` for the pass-four-only calibration diagnostic. Layer indices are zero-based and pass numbers are one-based.

Use validation results to choose the layer/pass schedule and ranks. When they are fixed, run the matching command on `--split test` with a separate label. The held-out projection CSV includes every fitted layer, pass, arm and rank, with relative RMS error and the mean, p95 and p99 of per-token relative L2 error. Rollout emits aggregate and per-article CSVs for final-logit KL, top-1 agreement and next-token loss. Decode replays feed identical WikiText tokens through each arm so these metrics compare the same prefixes. Rollout accepts `--batch-size 8` to score eight equal-length article excerpts together. The benchmark has its own batch-size setting.

```bash
"$PY" plot.py runs/pilot/weighted/projection.csv runs/pilot/rank-error.png
"$PY" pilot.py benchmark --run runs/pilot --passes 4 --ranks 32,64,128
```

The eager timing probe defaults to 512 and 8,192 cached tokens with batch one. It repeats paired token sequences with a rotated arm order, measures synchronized decode latency, and records prefill through first logits, throughput and peak allocated CUDA memory. The dense depth controls change the number of **executed** passes and build fresh caches at each depth. Use `--batch-size` to repeat at a larger batch. Cache data are held separately for each run. Factors for all variants are resident in this prototype, so peak memory includes those factors. The timing probe uses Python hooks and standard SDPA. It measures the prototype and its overhead. Production low-bit comparisons, fused kernels, free-generation task evaluation, and Inkling are later experiment stages.

## Full replication and method-note experiments

From the repository root, run the following commands on a machine with two CUDA GPUs after downloading the pinned checkpoint as shown above. Set `OURO_RUNS` to a persistent directory for the raw traces and factors.

```bash
export OURO_RUNS="$PWD/runs"
bash run_replication.sh results/pilot
bash run_method.sh results/pilot
python3 summarize_method.py results/pilot
```

The matched forward timing study reads factors fitted from the same calibration traces and compares the native, hook-based and in-forward paths. From the repository root, set `RUN` to a completed pilot run, then use a fresh output directory.

```bash
python3 forward_benchmark.py --data /tmp/ouro-anchored-low-rank/data --run "$RUN" --fit-name weighted --out results/forward
python3 plot_forward.py results/forward
```
