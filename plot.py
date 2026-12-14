"""Plot held-out rank/error measurements from the pilot CSV."""
import argparse
import csv
import os
import statistics
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ouro-anchored-low-rank/.cache/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projection_csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--layer", type=int)
    args = parser.parse_args()
    with args.projection_csv.open() as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == args.split
                and (args.layer is None or int(r["layer"]) == args.layer)]
    if not rows:
        raise ValueError("No matching rows")
    ranks = sorted({int(row["rank"]) for row in rows if int(row["rank"]) > 0})
    fig, grid = plt.subplots(2, 3, sharex=True, figsize=(11, 6), layout="constrained")
    for row_index, (metric, label) in enumerate((
        ("relative_rms", "Relative RMS projection error"),
        ("p95_relative_l2", "p95 relative L2 projection error"),
    )):
        for ax, pass_number in zip(grid[row_index], (2, 3, 4)):
            def value(arm, rank):
                return statistics.median(float(r[metric]) for r in rows if
                                         (int(r["pass"]), r["arm"], int(r["rank"]))
                                         == (pass_number, arm, rank))
            ax.plot(ranks, [value("direct", rank) for rank in ranks], "o-", label="Direct low rank")
            ax.plot(ranks, [value("anchored", rank) for rank in ranks], "o-", label="Anchored low rank")
            ax.axhline(value("anchor", 0), linestyle="--", color="0.35", label="Anchor only")
            ax.set_xscale("log", base=2)
            ax.set_xticks(ranks, [str(rank) for rank in ranks])
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.25)
            if row_index == 0:
                ax.set_title(f"Pass {pass_number}")
            else:
                ax.set_xlabel("Requested rank")
        grid[row_index, 0].set_ylabel(label)
    grid[0, 0].legend(frameon=False, fontsize=8)
    target = "median across layers" if args.layer is None else f"layer {args.layer}"
    fig.suptitle(f"Ouro gate/up projection error · {args.split} · {target}")
    fig.savefig(args.output, dpi=175)


if __name__ == "__main__":
    main()
