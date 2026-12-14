"""Measure the same rank-32 pass-four correction with hooks and inside the Ouro layer."""
import argparse
import csv
import json
import random
from contextlib import contextmanager, ExitStack, nullcontext
from pathlib import Path
from statistics import median
from types import MethodType

import numpy as np
import torch

from data import articles
from ouro import DecodeIntervention, load_model
from pilot import logits_replay, timed_replay
from projection import project

MODES = ("native", "hook_dense", "inline_dense", "hook_anchored", "inline_anchored")
CASES = ((1, 512), (1, 8192), (4, 512))


class InlineDecode:
    def __init__(self, model):
        self.model = model

    def decode(self, ids, cache):
        # The decoder stack passes these kwargs into each physical layer.
        # Each token gets fresh storage, including subsequent calls with the same cache.
        return self.model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1,
                          exit_at_step=3, use_weighted_exit=False, loop_anchors={})


@contextmanager
def inline_forward(model, factors):
    """Temporarily bind a decoder forward to the pinned model. No hooks are registered."""
    with ExitStack() as restore:
        for index, layer in enumerate(model.model.layers):
            native = layer.forward
            layer_factors = None if factors is None else factors[index]

            def layer_forward(self, hidden_states, attention_mask=None, position_ids=None,
                              past_key_value=None, use_cache=False, cache_position=None,
                              position_embeddings=None, current_ut=0, loop_anchors=None,
                              _factors=layer_factors, _index=index, **kwargs):
                residual = hidden_states
                attention, _ = self.self_attn(
                    hidden_states=self.input_layernorm(hidden_states),
                    attention_mask=attention_mask, position_ids=position_ids,
                    past_key_value=past_key_value, use_cache=use_cache, cache_position=cache_position,
                    position_embeddings=position_embeddings, current_ut=current_ut, **kwargs,
                )
                residual = residual + self.input_layernorm_2(attention)
                x = self.post_attention_layernorm(residual)
                mlp = self.mlp
                if _factors is None or loop_anchors is None or current_ut in (1, 2):
                    y = mlp(x)
                elif current_ut == 0:
                    gate, up = mlp.gate_proj(x), mlp.up_proj(x)
                    loop_anchors[_index] = (x, gate, up)
                    y = mlp.down_proj(mlp.act_fn(gate) * up)
                else:
                    anchor, gate, up = loop_anchors.pop(_index)
                    dg, du = project(x - anchor, _factors, 32).chunk(2, dim=-1)
                    y = mlp.down_proj(mlp.act_fn(gate + dg) * (up + du))
                return residual + self.post_attention_layernorm_2(y)

            if "forward" in vars(layer):
                restore.callback(setattr, layer, "forward", native)
            else:
                restore.callback(delattr, layer, "forward")
            layer.forward = MethodType(layer_forward, layer)
        yield InlineDecode(model)


def arm(model, mode, factors):
    if mode == "native":
        return nullcontext(None)
    anchored = mode.endswith("anchored")
    if mode.startswith("inline"):
        return inline_forward(model, factors if anchored else None)
    return DecodeIntervention(model, tuple(range(24)), "anchored" if anchored else "dense",
                              (4,), 32, factors if anchored else None)


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parity(model, factors, run, device):
    articles_test = json.loads((run / "prompts.json").read_text())["test"]
    meta = json.loads((run / "traces.json").read_text())
    context, steps = meta["context"], meta["steps"]
    result = {mode: dict(tokens=0, max_abs=0., nll_sum=0.) for mode in MODES}
    for start in range(0, len(articles_test), 8):
        ids = torch.tensor([a["ids"] for a in articles_test[start:start+8]], device=device)
        target = ids[:, context+1:context+steps+1]
        previous = {}
        for mode in ("native", "hook_dense", "inline_dense", "hook_anchored", "inline_anchored"):
            with arm(model, mode, factors) as patch:
                logits = logits_replay(model, ids, context, steps, patch)
            if mode in ("native", "hook_anchored"):
                previous[mode] = logits
            ref = previous["hook_anchored" if mode.endswith("anchored") else "native"]
            diff = (logits - ref).abs().max().item()
            result[mode]["max_abs"] = max(result[mode]["max_abs"], diff)
            if diff != 0:
                raise RuntimeError(f"{mode} differed from its reference by {diff}")
            nll = -logits.log_softmax(-1).gather(-1, target.unsqueeze(-1)).sum(dtype=torch.float64)
            result[mode]["nll_sum"] += nll.item()
            result[mode]["tokens"] += target.numel()
    for rec in result.values():
        rec["perplexity"] = float(np.exp(rec["nll_sum"] / rec["tokens"]))
    return result


def summarize(records):
    rows = []
    rng = np.random.default_rng(42)
    for batch, context in CASES:
        case = [r for r in records if (r["batch"], r["context"]) == (batch, context)]
        for mode in MODES:
            group = [r for r in case if r["mode"] == mode]
            times = np.concatenate([r["token_ms"] for r in group])
            summary = dict(batch=batch, context=context, mode=mode, median_ms=median(times),
                           p95_ms=float(np.quantile(times, .95)))
            baselines = ["native"]
            if mode == "inline_anchored":
                baselines.extend(["inline_dense", "hook_anchored"])
            for base in ("native", "inline_dense", "hook_anchored"):
                keys = [f"vs_{base}_{suffix}" for suffix in ("pct", "ci_low", "ci_high")]
                summary.update(dict.fromkeys(keys, None))
                if base in baselines:
                    refs = {r["repeat"]: median(r["token_ms"]) for r in case if r["mode"] == base}
                    ratios = [100 * (median(r["token_ms"]) / refs[r["repeat"]] - 1) for r in group]
                    bootstrap = np.median(rng.choice(ratios, (10000, len(ratios))), axis=1)
                    summary.update(zip(keys, (median(ratios), *np.quantile(bootstrap, [.025,.975]))))
            rows.append(summary)
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/tmp/Ouro-1.4B"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--fit-name", default="weighted-forward")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_float32_matmul_precision("highest")
    model, tokenizer = load_model(args.model, "cuda:0", torch.bfloat16)
    factors = {}
    for layer in range(24):
        saved = torch.load(args.run / args.fit_name / f"{layer:02}.pt", map_location="cpu", weights_only=True)
        left, right = saved["anchored"]
        factors[layer] = (left[:, :32].to("cuda", torch.bfloat16).contiguous(),
                          right[:32].to("cuda", torch.bfloat16).contiguous())
    checked = parity(model, factors, args.run, "cuda")
    (args.out / "parity.json").write_text(json.dumps(checked, indent=2))
    print("Exact logit parity passed for all held-out tokens", flush=True)

    steps = 32
    corpus = []
    for article in articles(args.data, "test"):
        corpus.extend(tokenizer.encode(article, add_special_tokens=False, verbose=False))
        corpus.append(tokenizer.eos_token_id)
        if len(corpus) >= max(batch*(context+steps) for batch,context in CASES):
            break
    records = []
    rng = random.Random(7)
    for batch, context in CASES:
        ids = torch.tensor(corpus[:batch*(context+steps)], device="cuda").reshape(batch,-1)
        order = list(MODES)
        rng.shuffle(order)
        repeats = [order]
        # Five rotations and their reversals: every mode occupies every position twice.
        rotations = [order[n:]+order[:n] for n in range(len(order))]
        balanced = rotations + [o[::-1] for o in rotations]
        rng.shuffle(balanced)
        repeats.extend(balanced)
        for repeat, ordering in enumerate(repeats, start=-1):
            for position, mode in enumerate(ordering):
                with arm(model, mode, factors) as patch:
                    _, times, _ = timed_replay(model, ids, context, steps, 4, patch, "cuda")
                if repeat >= 0:
                    records.append(dict(batch=batch, context=context, repeat=repeat, position=position,
                                        mode=mode, token_ms=times))
            if repeat in (0, 4, 9):
                print(f"batch={batch} context={context} completed repeat {repeat+1}/10", flush=True)
    (args.out / "timing-raw.json").write_text(json.dumps(dict(
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), dtype="bf16", attention="sdpa",
        passes=4, corrected_pass=4, rank=32, layers=24, measures=records), indent=2))
    write_csv(args.out / "timing.csv", summarize(records))


if __name__ == "__main__":
    main()
