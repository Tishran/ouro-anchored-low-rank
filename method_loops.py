"""Whole-loop single-token JVPs with fixed, pass-specific prefix caches, plus true 4/5/6-pass replay."""
import argparse
import json
import math
from pathlib import Path

import torch

from method_subspace import save_csv
from ouro import dense_depth, forward, load_model
from pilot import prefill


class Prefix:
    """Supply historical KV plus this token's KV without mutating the reference prefix."""
    def __init__(self, cache):
        self.cache = cache

    def update(self, k, v, index, cache_kwargs=None):
        return (torch.cat((self.cache.key_cache[index], k), dim=-2),
                torch.cat((self.cache.value_cache[index], v), dim=-2))


def loop_maps(model, ids):
    stack = model.model
    length = ids.shape[1]-1
    cache = prefill(model, ids[:, :-1])
    prefix = Prefix(cache)
    position = torch.tensor([length], device=ids.device)
    hidden = stack.embed_tokens(ids[:, -1:])
    rotary = stack.rotary_emb(hidden, position[None])
    states = [hidden]
    maps = []
    for p in range(4):
        def step(x, p=p):
            for layer in stack.layers:
                x = layer(x, attention_mask=None, position_ids=position[None], past_key_value=prefix,
                          use_cache=True, cache_position=position, position_embeddings=rotary, current_ut=p)
            return stack.norm(x)
        hidden = step(hidden)
        maps.append(step)
        states.append(hidden)
    actual = forward(model, ids[:, -1:], cache).logits
    calculated = model.lm_head(states[-1])
    discrepancy = ((actual - calculated).norm() / actual.norm()).item()
    if discrepancy > 1e-4:
        raise RuntimeError(f"Fixed-prefix map disagrees with Ouro: relative logits {discrepancy}")
    # Reference forward mutated cache. Freeze each pass's original prefix length for JVP calls.
    for i in range(len(cache.key_cache)):
        cache.key_cache[i] = cache.key_cache[i][:, :, :length, :]
        cache.value_cache[i] = cache.value_cache[i][:, :, :length, :]
    return states, maps, discrepancy


def jacobian_diagnostics(step, state, iterations=32):
    def jvp(v):
        return torch.func.jvp(step, (state,), (v.reshape_as(state),))[1].flatten()

    vec = torch.randn_like(state).flatten()
    vec /= vec.norm()
    jv = jvp(vec)
    epsilon = 0.001 * state.norm()
    displacement = epsilon * vec.reshape_as(state)
    finite = ((step(state + displacement) - step(state - displacement)) / (2 * epsilon)).flatten()
    fd_error = ((finite - jv).norm() / jv.norm()).item()
    v = vec.clone()
    growth = []
    for _ in range(16):
        w = jvp(v)
        growth.append(w.norm().item())
        v = w / w.norm().clamp_min(1e-20)

    basis = torch.zeros((state.numel(), iterations+1), device=state.device)
    h = torch.zeros((iterations+1, iterations), device=state.device)
    basis[:, 0] = vec
    for j in range(iterations):
        Q = basis[:, :j+1]
        w = jvp(basis[:, j])
        for _ in range(2):
            c = Q.T @ w
            w -= Q @ c
            h[:j+1, j] += c
        h[j+1, j] = w.norm()
        if h[j+1, j] < 1e-10:
            break
        basis[:, j+1] = w / h[j+1, j]
    size = j+1
    vals, vectors = torch.linalg.eig(h[:size, :size].double().cpu())
    i = vals.abs().argmax()
    dominant = vals[i].item()
    residual = float(h[size, size-1]) * abs(vectors[-1, i].item()) / max(abs(dominant), 1e-12)
    return dict(power_norm_16=growth[-1], power_norm_tail_min=min(growth[-4:]),
                power_norm_tail_max=max(growth[-4:]), arnoldi_steps=size,
                ritz_radius=abs(dominant), ritz_real=dominant.real, ritz_imag=dominant.imag,
                ritz_relative_residual=residual, jvp_fd_relative_error=fd_error)


@torch.no_grad()
def local_analysis(run, out):
    torch.manual_seed(55)
    model, _ = load_model(Path("/tmp/Ouro-1.4B"), "cuda", torch.float32)
    model.requires_grad_(False)
    model.config._attn_implementation = "eager"
    prompts = json.loads((run / "prompts.json").read_text())["test"]
    context = json.loads((run / "traces.json").read_text())["context"]
    measurements = []
    for n, article in enumerate(prompts[::4]):
        pos = context + (n*9 % 64)
        ids = torch.tensor([article["ids"][:pos+1]], device="cuda")
        states, maps, discrepancy = loop_maps(model, ids)
        diffs = [(b-a).norm().item() for a, b in zip(states, states[1:])]
        for j in (1, 2, 3):
            values = jacobian_diagnostics(maps[j], states[j])
            measurements.append(dict(article_sha256=article["article_sha256"], position=pos, pass_number=j+1,
                                     increment_ratio=diffs[j]/diffs[j-1], increment_norm=diffs[j],
                                     map_logit_relative_error=discrepancy, **values))
        print("Jacobian article", n+1, "of", len(prompts[::4]), flush=True)
    save_csv(out / "jacobian.csv", measurements)


@torch.inference_mode()
def depth_analysis(run, out):
    model, _ = load_model(Path("/tmp/Ouro-1.4B"), "cuda", torch.bfloat16)
    prompts = json.loads((run / "prompts.json").read_text())["test"]
    meta = json.loads((run / "traces.json").read_text())
    context, steps = meta["context"], meta["steps"]
    records = []
    for start in range(0, len(prompts), 8):
        batch = prompts[start:start+8]
        ids = torch.tensor([p["ids"] for p in batch], device="cuda")
        ref = None
        for depth in (4, 5, 6):
            with dense_depth(model, depth):
                cache = prefill(model, ids[:, :context], depth)
                outputs = [forward(model, ids[:, pos:pos+1], cache, readout_depth=depth).logits[:, -1].float()
                           for pos in range(context, context+steps)]
                del cache
            logs = torch.stack(outputs, dim=1).log_softmax(-1)
            if depth == 4:
                ref = logs
            nll = -logs.gather(-1, ids[:, context+1:context+steps+1, None]).squeeze(-1).mean(1)
            kl = (ref.exp() * (ref-logs)).sum(-1).mean(1)
            agree = (ref.argmax(-1)==logs.argmax(-1)).float().mean(1)
            for article, values in zip(batch, torch.stack((nll,kl,agree),1).tolist()):
                records.append(dict(depth=depth, article_sha256=article["article_sha256"], tokens=steps,
                                    nll=values[0], kl_from_four=values[1], top1_agreement=values[2]))
    save_csv(out / "depth-paired.csv", records)
    for depth in (4,5,6):
        group = [r["nll"] for r in records if r["depth"]==depth]
        print("Depth", depth, "perplexity", math.exp(sum(group)/len(group)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision("highest")
    if not (args.out / "depth-paired.csv").exists():
        depth_analysis(args.run, args.out)
    if not (args.out / "jacobian.csv").exists():
        local_analysis(args.run, args.out)


if __name__ == "__main__":
    main()
