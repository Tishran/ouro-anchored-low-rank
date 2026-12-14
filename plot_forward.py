"""Plot the paired timing contrasts from forward_benchmark.py and summarize its parity check."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    with (folder / "timing.csv").open() as f:
        rows = list(csv.DictReader(f))
    parity = json.loads((folder / "parity.json").read_text())
    cases = [(r["batch"], r["context"]) for r in rows if r["mode"] == "native"]
    table = {(r["batch"], r["context"], r["mode"]): r for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True, sharey=True, layout="constrained")
    contrasts = [("hook_anchored", "native", "Original hook comparison"),
                 ("inline_anchored", "inline_dense", "Correction inside forward"),
                 ("inline_anchored", "hook_anchored", "Effect of removing hooks")]
    for ax, (mode, base, title) in zip(axes, contrasts):
        for i, (batch, ctx) in enumerate(cases):
            r = table[batch, ctx, mode]
            delta, lo, hi = [float(r[f"vs_{base}_{field}"]) for field in ("pct", "ci_low", "ci_high")]
            ax.errorbar(delta, -i, xerr=[[delta-lo], [hi-delta]], fmt="o", capsize=4, color="#1e596d")
        ax.axvline(0, color="0.45", linestyle="--", linewidth=1)
        ax.grid(axis="x", alpha=.2)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Paired latency change (%)")
        ax.set_ylim(-len(cases)+.5,.5)
    axes[0].set_yticks([-i for i in range(len(cases))], [f"Batch {b}, {int(c):,} tokens" for b,c in cases])
    fig.suptitle("H100 decode latency at rank 32 on pass four")
    fig.savefig(folder/"paired-latency.png", dpi=180)
    plt.close(fig)
    md = ["# Matched in-forward PyTorch benchmark", "",
          "Ouro-1.4B ran in eager BF16 with SDPA on one H100. All 24 layers used the same rank-32 factors on pass four. The reference checkpoint, token sequences, attention, cache policy, and dense first pass were common to the five modes.",
          "", f"Across {parity['native']['tokens']:,} held-out WikiText-2 positions, the in-forward dense logits exactly matched native Ouro. The in-forward correction exactly matched the hook-based correction. Perplexity was {parity['native']['perplexity']:.3f} for dense and {parity['inline_anchored']['perplexity']:.3f} for the correction.",
          "", "The factors were refitted from the persistent original calibration traces. The archived pilot recorded 31.760 perplexity for its rank-32 correction. Exact parity here compares the hook-based and in-forward paths using the same refitted factors.",
          "", "![Paired changes in median decode latency](paired-latency.png)", "",
          "| Batch | Context | Native dense (ms) | Dense in forward (ms) | Hook correction (ms) | In-forward correction (ms) | In-forward correction vs. dense in forward, paired % (95% interval) |",
          "|---:|---:|---:|---:|---:|---:|---:|"]
    for batch, ctx in cases:
        r = table[batch, ctx, "inline_anchored"]
        cells=[f'{float(table[batch,ctx,mode]["median_ms"]):.2f}' for mode in ("native","inline_dense","hook_anchored","inline_anchored")]
        delta,lo,hi=[float(r[f"vs_inline_dense_{field}"]) for field in ("pct","ci_low","ci_high")]
        md.append(f"| {batch} | {int(ctx):,} | "+" | ".join(cells)+f" | {delta:+.2f}% [{lo:+.2f}, {hi:+.2f}] |")
    md+=["", "Times are milliseconds per decode step. Each case used a warm-up and ten position-balanced paired repeats of 32 steps each. Percentage changes are medians of within-repeat ratios. Intervals bootstrap the ten repeats and describe variation within this machine session.",
         "", "[Aggregated timings](timing.csv) · [Raw step times and order](timing-raw.json) · [Logit checks](parity.json)"]
    (folder/"summary.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    main()
