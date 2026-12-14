"""Run the fixed-depth Ouro projection pilot in separable stages."""
import argparse
import csv
import json
import math
import os
import statistics
import time
from functools import partial
from pathlib import Path

SCRATCH = Path("/tmp/ouro-anchored-low-rank")
RUNS = Path(os.environ.get("OURO_RUNS", "runs")).resolve()
DATA_DIR = SCRATCH / "data"
os.environ.setdefault("HF_HOME", str(SCRATCH / ".cache" / "huggingface"))

import numpy as np
import torch

import data
from ouro import DecodeIntervention, MODEL_REVISION, dense_depth, forward, load_model
from projection import fit_factors, moment, projection_errors, stacked_weight, transformed_rows


def numbers(value):
    sequence = tuple(sorted(set(map(int, value.split(",")))))
    if not sequence:
        raise argparse.ArgumentTypeError("Provide a comma-separated list")
    return sequence


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def open_run(path):
    metadata = read_json(path / "traces.json")
    if metadata["model_revision"] != MODEL_REVISION or metadata["dataset_revision"] != data.REVISION:
        raise ValueError("This run was produced with a different model or dataset revision")
    return metadata


def prefill(model, ids, depth=4):
    result = forward(model, ids, readout_depth=depth)
    cache = result.past_key_values
    if cache.get_seq_length() != ids.shape[1] or len(cache.key_cache) != depth * len(model.model.layers):
        raise RuntimeError("Unexpected prefill cache size or loop layout")
    return cache


def capture(args, model, tokenizer):
    if args.run.exists():
        raise FileExistsError(f"Trace run already exists: {args.run}; use a fresh --run path")
    args.run.mkdir(parents=True)
    counts = dict(calibration=args.calibration, validation=args.validation, test=args.test)
    prompts = data.samples(args.data, tokenizer, counts, args.context + args.steps + 1, args.seed)
    if args.shards > 1:
        if not 0 <= args.shard < args.shards:
            raise ValueError("Invalid trace shard")
        prompts = {split: rows[len(rows) * args.shard // args.shards:
                               len(rows) * (args.shard + 1) // args.shards]
                   for split, rows in prompts.items()}
        counts = {split: len(rows) for split, rows in prompts.items()}
    layers_dir = args.run / "traces"
    layers_dir.mkdir()
    with DecodeIntervention(model, args.layers, trace=True) as intervention:
        for split, rows in prompts.items():
            arrays = [
                np.lib.format.open_memmap(
                    layers_dir / f"{split}-{layer:02}.npy", mode="w+", dtype=np.float32,
                    shape=(len(rows) * args.steps, 4, model.config.hidden_size),
                )
                for layer in args.layers
            ]
            for prompt_index, prompt in enumerate(rows):
                tokens = torch.tensor([prompt["ids"]], device=args.device)
                cache = prefill(model, tokens[:, :args.context])
                for step in range(args.steps):
                    pos = args.context + step
                    _, inputs = intervention.decode(tokens[:, pos:pos + 1], cache)
                    for array, states in zip(arrays, inputs[:, 0].float().cpu().numpy()):
                        array[prompt_index * args.steps + step] = states
                del cache
                if (prompt_index + 1) % 16 == 0 or prompt_index + 1 == len(rows):
                    print(f"Traced {split}: {prompt_index + 1}/{len(rows)} articles", flush=True)
            for array in arrays:
                array.flush()
            del arrays, array

    write_json(args.run / "prompts.json", prompts)
    write_json(args.run / "traces.json", {
        "model_revision": MODEL_REVISION, "dataset_revision": data.REVISION,
        "dtype": args.dtype, "backend": "sdpa", "seed": args.seed, "layers": args.layers,
        "context": args.context, "steps": args.steps, "rows_per_pass": {
            split: count * args.steps for split, count in counts.items()
        },
    })


def calibrate(args, model):
    meta = open_run(args.run)
    output = args.run / args.fit_name
    output.mkdir()
    all_rows = []
    for layer in meta["layers"]:
        weight = stacked_weight(model.model.layers[layer].mlp)
        train = np.load(args.run / "traces" / f"calibration-{layer:02}.npy", mmap_mode="r")
        factors = {}
        for arm in ("direct", "anchored"):
            transform = partial(transformed_rows, arm=arm, passes=args.fit_passes)
            covariance = moment(train, transform, weight.device, args.block_size)
            factors[arm] = fit_factors(weight, covariance, max(args.ranks), args.objective, args.rcond)
        torch.save({k: tuple(t.cpu() for t in v) for k, v in factors.items()}, output / f"{layer:02}.pt")
        for split in ("validation", "test"):
            values = np.load(args.run / "traces" / f"{split}-{layer:02}.npy", mmap_mode="r")
            for row in projection_errors(weight, values, factors, args.ranks, weight.device, args.block_size):
                all_rows.append(dict(split=split, layer=layer, **row))
        print(f"Fit and scored layer {layer}", flush=True)

    write_csv(output / "projection.csv", all_rows)
    write_json(output / "fit.json", {
        "objective": args.objective, "rcond": args.rcond, "fit_passes": args.fit_passes,
        "ranks": args.ranks, "rows_per_pass": meta["rows_per_pass"]["calibration"],
    })


def configurations(args, model, layers):
    yield "dense", 0, None
    yield "anchor", 0, None
    output = args.run / args.fit_name
    meta = read_json(output / "fit.json")
    files = {
        layer: torch.load(output / f"{layer:02}.pt", map_location="cpu", weights_only=True)
        for layer in layers
    }
    dtype = model.model.embed_tokens.weight.dtype
    for arm in ("direct", "anchored"):
        if any(rank not in meta["ranks"] for rank in args.ranks):
            raise ValueError("Requested rollout or timing ranks must have been included in fit")
        for rank in args.ranks:
            # Compact active factors so smaller ranks use contiguous storage during replay.
            compact = {
                layer: (files[layer][arm][0][:, :rank].to(args.device, dtype).contiguous(),
                        files[layer][arm][1][:rank].to(args.device, dtype).contiguous())
                for layer in layers
            }
            yield arm, rank, compact


def logits_replay(model, ids, context, steps, intervention=None):
    cache = prefill(model, ids[:, :context])
    outputs = []
    for step in range(steps):
        token = ids[:, context + step:context + step + 1]
        result = forward(model, token, cache) if intervention is None else intervention.decode(token, cache)
        outputs.append(result.logits[:, -1].float())
    return torch.stack(outputs, dim=1)


def rollout(args, model):
    meta = open_run(args.run)
    layers = args.layers or meta["layers"]
    if not set(layers) <= set(meta["layers"]):
        raise ValueError("Rollout layers must have fitted factors")
    prompts = read_json(args.run / "prompts.json")[args.split]
    if args.limit:
        prompts = prompts[:args.limit]
    context, steps = meta["context"], meta["steps"]
    variants = list(configurations(args, model, layers))
    scores = {(arm, rank): [] for arm, rank, _ in variants}
    paired_rows = []
    for start in range(0, len(prompts), args.batch_size):
        batch = prompts[start:start + args.batch_size]
        ids = torch.tensor([row["ids"] for row in batch], device=args.device)
        target = ids[:, context + 1:context + steps + 1]
        reference = logits_replay(model, ids, context, steps)
        log_ref = reference.log_softmax(-1)
        for arm, rank, factors in variants:
            if arm == "dense":
                logits = reference
            else:
                with DecodeIntervention(model, layers, arm, args.passes, rank, factors) as patch:
                    logits = logits_replay(model, ids, context, steps, patch)
            log_prob = logits.log_softmax(-1)
            kl = (log_ref.exp() * (log_ref - log_prob)).sum(-1).clamp_min(0)
            nll = -log_prob.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            match = reference.argmax(-1) == logits.argmax(-1)
            per_token = torch.stack((kl, nll, match), dim=-1).cpu()
            scores[arm, rank].append(per_token.flatten(0, 1))
            for row, article_scores in zip(batch, per_token.mean(dim=1).tolist()):
                mean_kl, mean_nll, top1_agreement = article_scores
                paired_rows.append(dict(
                    arm=arm, rank=rank, article_sha256=row["article_sha256"], tokens=steps,
                    mean_kl=mean_kl, mean_nll=mean_nll, top1_agreement=top1_agreement,
                ))
        finished = start + len(batch)
        if finished % 8 == 0 or finished == len(prompts):
            print(f"Replayed {args.split}: {finished}/{len(prompts)} articles", flush=True)
    label = args.label
    output_rows = []
    for (arm, rank), score in scores.items():
        kl, nll, match = torch.cat(score).T
        output_rows.append(dict(
            arm=arm, rank=rank, tokens=len(kl), mean_kl=kl.mean().item(),
            p95_kl=kl.quantile(0.95).item(), top1_agreement=match.mean().item(),
            nll=nll.mean().item(), perplexity=math.exp(nll.mean().item()),
        ))
    write_csv(args.run / f"{label}.csv", output_rows)
    write_csv(args.run / f"{label}-paired.csv", paired_rows)
    write_json(args.run / f"{label}.json", {
        "fit": args.fit_name, "split": args.split, "articles": len(prompts), "context": context,
        "steps": steps, "layers": list(layers), "passes": args.passes, "dtype": args.dtype,
        "batch_size": args.batch_size,
    })


def timed_replay(model, ids, context, steps, depth, patch, device):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    tic = time.perf_counter()
    cache = prefill(model, ids[:, :context], depth)
    torch.cuda.synchronize(device)
    prefill_ms = 1000 * (time.perf_counter() - tic)
    per_token = []
    for step in range(steps):
        token = ids[:, context + step:context + step + 1]
        tic = time.perf_counter()
        if patch is None:
            forward(model, token, cache, readout_depth=depth)
        else:
            patch.decode(token, cache)
        torch.cuda.synchronize(device)
        per_token.append(1000 * (time.perf_counter() - tic))
    peak_mib = torch.cuda.max_memory_allocated(device) / 2**20
    return prefill_ms, per_token, peak_mib


def benchmark(args, model, tokenizer):
    meta = open_run(args.run)
    layers = args.layers or meta["layers"]
    if not set(layers) <= set(meta["layers"]):
        raise ValueError("Benchmark layers must have fitted factors")
    if not torch.device(args.device).type == "cuda":
        raise ValueError("Timing requires CUDA")
    variants = [(a, r, f, 4) for a, r, f in configurations(args, model, layers)]
    variants += [("dense", 0, None, depth) for depth in args.dense_depths if depth < 4]
    width = max(args.contexts) + args.steps
    tokens = []
    for article in data.articles(args.data, "test"):
        tokens.extend(tokenizer.encode(article, add_special_tokens=False, verbose=False))
        tokens.append(tokenizer.eos_token_id)
        if len(tokens) >= args.batch_size * width:
            break
    if len(tokens) < args.batch_size * width:
        raise ValueError("WikiText test split is too short for the requested timing batch")
    ids = torch.tensor(tokens[:args.batch_size * width], device=args.device).reshape(args.batch_size, width)
    records = []
    for context in args.contexts:
        for repeat in range(-1, args.repeats):
            offset = max(repeat, 0) % len(variants)
            order = variants[offset:] + variants[:offset]
            for arm, rank, factors, depth in order:
                with dense_depth(model, depth):
                    if arm == "dense":
                        measurement = timed_replay(model, ids, context, args.steps, depth, None, args.device)
                    else:
                        with DecodeIntervention(model, layers, arm, args.passes, rank, factors) as patch:
                            measurement = timed_replay(model, ids, context, args.steps, depth, patch, args.device)
                if repeat >= 0:
                    prefill_ms, decode, peak_mib = measurement
                    records.append(dict(
                        context=context, batch=args.batch_size, repeat=repeat, arm=arm, rank=rank,
                        depth=depth, prefill_ms=prefill_ms, token_ms=decode, peak_mib=peak_mib,
                    ))
            print(f"Timing {context} tokens: {'warm-up' if repeat < 0 else repeat + 1}", flush=True)
    summaries = []
    for context in args.contexts:
        for arm, rank, _, depth in variants:
            matched = [r for r in records if (r["context"], r["arm"], r["rank"], r["depth"])
                       == (context, arm, rank, depth)]
            times = [ms for r in matched for ms in r["token_ms"]]
            summaries.append(dict(
                context=context, batch=args.batch_size, arm=arm, rank=rank, depth=depth,
                median_ms_per_step=statistics.median(times), p95_ms_per_step=float(np.quantile(times, 0.95)),
                tokens_per_second=args.batch_size * 1000 * len(times) / sum(times),
                median_prefill_ms=statistics.median(r["prefill_ms"] for r in matched),
                peak_mib=max(r["peak_mib"] for r in matched),
            ))
    write_json(args.run / f"{args.label}-raw.json", {
        "fit": args.fit_name, "layers": list(layers), "passes": args.passes, "dtype": args.dtype,
        "gpu": torch.cuda.get_device_name(torch.device(args.device)), "measurements": records,
    })
    write_csv(args.run / f"{args.label}.csv", summaries)


def parse_args():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", type=Path, default=Path("/tmp/Ouro-1.4B"))
    common.add_argument("--device", default="cuda:0")
    common.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    common.add_argument("--run", type=Path, default=RUNS / "pilot")
    fitted = argparse.ArgumentParser(add_help=False)
    fitted.add_argument("--fit-name", default="weighted")
    fitted.add_argument("--ranks", type=numbers, default=(32, 64, 128, 256))
    scheduled = argparse.ArgumentParser(add_help=False)
    scheduled.add_argument("--passes", type=numbers, default=(4,), help="One-based pass numbers")
    scheduled.add_argument("--layers", type=numbers, help="Zero-based physical layer indices")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    download = sub.add_parser("fetch-data")
    download.add_argument("--data", type=Path, default=DATA_DIR)
    download.add_argument("--endpoint", default=data.HUB_ENDPOINT)
    trace = sub.add_parser("trace", parents=[common])
    trace.add_argument("--data", type=Path, default=DATA_DIR)
    trace.add_argument("--layers", type=numbers, default=tuple(range(24)))
    trace.add_argument("--shard", type=int, default=0)
    trace.add_argument("--shards", type=int, default=1)
    trace.add_argument("--seed", type=int, default=7)
    trace.add_argument("--context", type=int, default=128)
    trace.add_argument("--steps", type=int, default=64)
    trace.add_argument("--calibration", type=int, default=256)
    trace.add_argument("--validation", type=int, default=32)
    trace.add_argument("--test", type=int, default=32)

    fit = sub.add_parser("fit", parents=[common, fitted])
    fit.add_argument("--objective", choices=("weighted", "pca"), default="weighted")
    fit.add_argument("--fit-passes", type=numbers, default=(2, 3, 4))
    fit.add_argument("--rcond", type=float, default=1e-6)
    fit.add_argument("--block-size", type=int, default=128)

    replay = sub.add_parser("rollout", parents=[common, fitted, scheduled])
    replay.add_argument("--split", choices=("validation", "test"), default="validation")
    replay.add_argument("--limit", type=int)
    replay.add_argument("--batch-size", type=int, default=1)
    replay.add_argument("--label", default="rollout")

    timing = sub.add_parser("benchmark", parents=[common, fitted, scheduled])
    timing.add_argument("--data", type=Path, default=DATA_DIR)
    timing.add_argument("--contexts", type=numbers, default=(512, 8192))
    timing.add_argument("--dense-depths", type=numbers, default=(1, 2, 3))
    timing.add_argument("--steps", type=int, default=32)
    timing.add_argument("--repeats", type=int, default=3)
    timing.add_argument("--batch-size", type=int, default=1)
    timing.add_argument("--label", default="timing")

    args = parser.parse_args()
    for name in ("layers", "passes", "fit_passes", "ranks", "dense_depths", "contexts"):
        value = getattr(args, name, None)
        bounds = dict(layers=(0, 23), passes=(2, 4), fit_passes=(2, 4), ranks=(1, 2048),
                      dense_depths=(1, 4), contexts=(1, 65536))
        if value and not all(bounds[name][0] <= item <= bounds[name][1] for item in value):
            parser.error(f"{name} must be in {bounds[name]}")
    for name in ("steps", "context", "block_size", "calibration", "validation", "test", "limit",
                 "batch_size", "repeats"):
        value = getattr(args, name, None)
        if value is not None and value < 1:
            parser.error(f"{name} must be positive")
    for name in ("label", "fit_name"):
        value = getattr(args, name, None)
        if value is not None and (not value or Path(value).name != value or value == ".."):
            parser.error(f"{name} must be a single path component")
    if args.command == "fit" and not 0 <= args.rcond < 1:
        parser.error("rcond must be in [0, 1)")
    if args.command == "benchmark" and max(args.contexts) + args.steps > 65536:
        parser.error("Timing context plus decode steps exceeds the model context")
    return args


@torch.inference_mode()
def main():
    args = parse_args()
    if args.command == "fetch-data":
        data.fetch(args.data, args.endpoint.rstrip("/"))
        return
    torch.set_float32_matmul_precision("highest")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model, tokenizer = load_model(args.model, args.device, dtype)
    if args.command == "trace":
        capture(args, model, tokenizer)
    elif args.command == "fit":
        calibrate(args, model)
    elif args.command == "rollout":
        rollout(args, model)
    else:
        benchmark(args, model, tokenizer)


if __name__ == "__main__":
    main()
