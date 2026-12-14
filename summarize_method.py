"""Verify both runs and generate tables, plots and an experiment summary on persistent storage."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import median

os.environ.setdefault("MPLCONFIGDIR","/tmp/ouro-anchored-low-rank/mpl-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, keys, metrics):
    groups={}
    for row in rows:
        key=tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row)
    return [dict(zip(keys,key), n_sites=len(group),
                 **{m:median(float(r[m]) for r in group) for m in metrics})
            for key,group in groups.items()]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    p=parser.parse_args().results
    pilot, method=p/"pilot",p/"method"
    roll=read(pilot/"test-pass4.csv")
    assert len(roll)==10 and all(int(r["tokens"])==2048 for r in roll)
    for label in ("val-pass4","val-pass2","val-pass3","val-pass234","test-pass4"):
        assert len(read(pilot/f"{label}-paired.csv"))==320
    assert len(read(pilot/"projection.csv"))==1440
    assert all(len(read(pilot/f"timing-batch{b}.csv"))==n for b,n in ((1,26),(4,13)))
    assert all((pilot/f"rank-error-{s}.png").is_file() for s in ("validation","test"))
    rows=[]
    for layer in range(24):
        site=read(method/f"layer-{layer:02}.csv")
        assert len(site)==432
        assert np.isfinite([float(x["projection_relative_rms"]) for x in site]).all()
        with np.load(method/f"spectrum-{layer:02}.npz") as spectra:
            assert len(spectra.files)==12
        rows.extend(site)
    summary=aggregate(rows,("pass_number","arm","objective","method","rank","k"),
                      ("heldout_energy","fraction_of_optimum","projection_relative_rms","projection_p95",
                       "fit_ms","fit_peak_mib","apply_ms","gap_ratio"))
    write(method/"site-medians.csv",summary)
    powers={}
    for row in rows:
        if row["method"]=="block_power":
            key=tuple(row[k] for k in ("layer","pass_number","arm","objective","rank"))
            powers.setdefault(key,[]).append(row)
    convergence=[]
    for key,group in powers.items():
        good=[int(r["k"]) for r in group if float(r["fraction_of_optimum"])>=.99]
        convergence.append(dict(zip(("layer","pass_number","arm","objective","rank"),key),
                                gap_ratio=float(group[0]["gap_ratio"]),first_measured_k=min(good) if good else ">16"))
    write(method/"convergence.csv",convergence)
    fig,axes=plt.subplots(2,3,figsize=(11,6),sharex=True,layout="constrained")
    for row_id,objective in enumerate(("input","output")):
        for i,pass_no in enumerate(("2","3","4")):
            ax=axes[row_id,i]
            for alg,k in (("full_svd","0"),("block_power","16"),("randomized_svd","2"),("cur","2")):
                g=sorted((r for r in summary if (r["pass_number"],r["objective"],r["arm"],r["method"],r["k"])
                          ==(pass_no,objective,"anchored",alg,k)),key=lambda r:int(r["rank"]))
                ax.plot([int(r["rank"]) for r in g],[r["projection_relative_rms"] for r in g],
                        marker=".",label=alg.replace("_"," "))
            ax.set_title(f"{objective.capitalize()} fit, pass {pass_no}")
            ax.set_xticks([8,16,32,64]); ax.grid(alpha=.22)
            if i==0: ax.set_ylabel("Median relative RMS error")
            if row_id==1: ax.set_xlabel("Rank")
    axes[0,0].legend(fontsize=8,frameon=False)
    fig.savefig(method/"projection-methods.png",dpi=170)
    plt.close(fig)
    jac=read(method/"jacobian.csv")
    depth=read(method/"depth-paired.csv")
    assert len(jac)==24 and len(depth)==96
    jac_stats=aggregate(jac,("pass_number",),("ritz_radius","increment_ratio","ritz_relative_residual",
                        "power_norm_16","jvp_fd_relative_error","map_logit_relative_error"))
    write(method/"jacobian-medians.csv",jac_stats)
    depth_stats=[]
    for d in (4,5,6):
        group=[r for r in depth if int(r["depth"])==d]
        assert len(group)==32
        depth_stats.append(dict(depth=d,tokens=sum(int(r["tokens"]) for r in group),
                                perplexity=math.exp(np.mean([float(r["nll"]) for r in group])),
                                top1_agreement=np.mean([float(r["top1_agreement"]) for r in group])))
    write(method/"depth-summary.csv",depth_stats)
    pp={ (r["arm"],r["rank"]):float(r["perplexity"]) for r in roll }
    assert abs(pp["dense","0"]-depth_stats[0]["perplexity"])<.01
    key=lambda r: (r["objective"],r["pass_number"],r["arm"],r["rank"],r["method"],r["k"])
    lookup={key(r):r for r in summary}
    assert all(len(read(method/f"synthetic-{i}.csv"))==13 for i in (0,1))
    md=["# Ouro replication and numerical linear algebra experiments","",
        f"Pass-four held-out perplexity was {pp['dense','0']:.3f} for dense, {pp['anchor','0']:.3f} for anchor-only, and {min(v for (a,_),v in pp.items() if a=='anchored'):.3f} for the best observed anchored low-rank arm.",
        "", "The pilot used 256 calibration, 32 validation and 32 test articles, with 64 decode steps each. The 24 physical layers were fit and tested at fixed depth. Raw repeated timings, per-article metrics and projection plots are in `pilot/`.",
        "", "## Method-note fits","",
        "Each layer and pass used 2,048 calibration rows and 512 held-out rows sampled across all respective articles. Input-space and projection-output-space fits use separate objectives. All linear algebra used FP32. Fit timing excludes trace capture and separately recorded weight QR and output-coordinate transforms. Full SVD time is shared across its four rank prefixes. CUR includes the cost of randomized pivot selection. These are calibration and diagnostic costs.",
        "", "Median held-out relative RMS projection error across the 24 layers, rank 32, pass four.",
        "", "| Objective | Arm | Full SVD | Power (16) | Randomized | CUR |","|---|---|---:|---:|---:|---:|"]
    for obj in ("input","output"):
        for arm in ("direct","anchored"):
            vals=[lookup[obj,"4",arm,"32",alg,k]["projection_relative_rms"]
                  for alg,k in (("full_svd","0"),("block_power","16"),("randomized_svd","2"),("cur","2"))]
            md.append(f"| {obj} | {arm} | "+" | ".join(f"{v:.4f}" for v in vals)+" |")
    md+=["",f"Block power reached 99% of exact same-rank calibration energy by iteration 16 in {sum(c['first_measured_k']!='>16' for c in convergence)}/{len(convergence)} fits. Per-site spectral gaps and iteration counts are in `method/convergence.csv`. The known-spectrum check reproduced the squared singular-value ratio per normal-operator iteration.",
         "", "## Whole-loop dynamics","",
         "Eight held-out tokens were probed in FP32 with fixed pass-specific historical KV. The whole-loop Jacobian acts on the current token's boundary state. Radius estimates use 32-step Arnoldi with Ritz residuals. The successive-update ratios measure the actual path across different pass-specific maps. A local Jacobian probe cannot establish global contraction or explain low rank causally.",
         "", "| Pass | Median Ritz radius | Relative Ritz residual | Observed increment ratio |","|---|---:|---:|---:|"]
    for r in jac_stats:
        md.append(f"| {r['pass_number']} | {r['ritz_radius']:.3f} | {r['ritz_relative_residual']:.4g} | {r['increment_ratio']:.3f} |")
    md+=["","Dense held-out perplexity with actual extended-depth caches was "+", ".join(f"{r['perplexity']:.3f} at {r['depth']} passes" for r in depth_stats)+".",
         "", "The SVD, CUR and power comparisons measure local held-out projection error. The standard pilot CSVs contain the end-to-end rollout and eager timing results for its original weighted factors."]
    (p/"summary.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    main()
