"""Small algebra and live checkpoint checks."""
import argparse
from pathlib import Path

from pilot import logits_replay
from ouro import DecodeIntervention, load_model
from projection import fit_factors, project
import torch
from torch import nn


def check_projection():
    torch.manual_seed(12)
    z = torch.randn(40, 8)
    weight = torch.randn(11, 8)
    covariance = z.T @ z / len(z)
    full = fit_factors(weight, covariance, 8, "weighted", 1e-6)
    torch.testing.assert_close(project(z, full, 8), z @ weight.T, atol=1e-5, rtol=1e-5)
    rank = 3
    truncated = fit_factors(weight, covariance, rank, "weighted", 1e-6)
    measured = (project(z, truncated, rank) - z @ weight.T).square().sum()
    optimum = torch.linalg.svdvals(z @ weight.T)[rank:].square().sum()
    torch.testing.assert_close(measured, optimum)

    # Real update path with a known native MLP and a full-rank identity basis.
    mlp = nn.Module()
    mlp.gate_proj = nn.Linear(8, 11, bias=False)
    mlp.up_proj = nn.Linear(8, 11, bias=False)
    mlp.down_proj = nn.Identity()
    mlp.act_fn = nn.Identity()
    native = lambda x: mlp.gate_proj(x) * mlp.up_proj(x)
    factors = {0: (torch.cat((mlp.gate_proj.weight, mlp.up_proj.weight)), torch.eye(8))}
    anchor_x, current_x = z[:3], z[3:6]
    for rank in (0, 8):
        patch = DecodeIntervention(None, (0,), "anchored", (4,), rank, factors)
        patch.current_pass[0] = 1
        patch.mlp_forward(0, mlp, native, anchor_x)
        patch.current_pass[0] = 4
        actual = patch.mlp_forward(0, mlp, native, current_x)
        torch.testing.assert_close(actual, native(current_x if rank else anchor_x),
                                   atol=1e-6 if rank else 0, rtol=1e-5 if rank else 0)
        assert not patch.anchors
    print("Verified weighted optimum, FP32 full-rank recovery and exact rank-zero reuse.", flush=True)


def check_model(path, device):
    model, tokenizer = load_model(path, device, torch.bfloat16)
    texts = [
        "The River Thames flows through London and several other towns in southern England.",
        "The planet Saturn has large icy rings and many moons that orbit it.",
    ]
    rows = [tokenizer.encode(t, add_special_tokens=False)[:10] for t in texts]
    ids = torch.tensor(rows, device=device)
    context, steps = 7, 3
    dense = logits_replay(model, ids, context, steps)
    with DecodeIntervention(model, (0, 23), trace=True) as patch:
        from pilot import prefill
        cache = prefill(model, ids[:, :context])
        outputs = []
        for pos in range(context, context + steps):
            output, trace = patch.decode(ids[:, pos:pos + 1], cache)
            assert trace.shape == (2, 2, 4, 2048)
            assert not patch.anchors and not patch.inputs
            outputs.append(output.logits[:, -1].float())
        torch.testing.assert_close(torch.stack(outputs, dim=1), dense, atol=0, rtol=0)
        del cache

    with DecodeIntervention(model, (0, 23), "anchor", (2, 4)) as patch:
        batch = logits_replay(model, ids, context, steps, patch)
        alone = torch.cat([logits_replay(model, row[None], context, steps, patch) for row in ids])
        assert not patch.anchors
        # BF16 kernels can round differently as the batch dimension changes.
        relative = ((batch - alone).norm(dim=-1) / alone.norm(dim=-1)).max().item()
        if relative > 0.06:
            raise AssertionError(f"Batched/independent replay differed by {relative:.3%}")
    print(f"Verified native logits, four-pass trace layout and batched anchor isolation ({relative:.3%} max relative logit difference).")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    check_projection()
    if args.model is not None:
        check_model(args.model, args.device)


if __name__ == "__main__":
    main()
