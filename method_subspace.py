"""Matrix-free power iteration, randomized and exact SVD, and inductive CUR on Ouro traces."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from ouro import load_model
from projection import stacked_weight

RANKS = (8, 16, 32, 64)
ITERATIONS = (0, 1, 2, 4, 8, 16)


def measured(function):
    torch.cuda.synchronize()
    start_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = function()
    torch.cuda.synchronize()
    return result, 1000 * (time.perf_counter() - start), (torch.cuda.max_memory_allocated()-start_mem)/2**20


def orth(matrix):
    return torch.linalg.qr(matrix, mode="reduced").Q


def exact_svd(matrix):
    return torch.linalg.svd(matrix, full_matrices=False, driver="gesvdj")


def indices_by_article(articles, steps, per_article, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([i * steps + np.sort(rng.choice(steps, per_article, replace=False))
                           for i in range(articles)])


def pivots(basis):
    # Column-pivoted Gram-Schmidt on basis.T. Selected features are original coordinates.
    residual = basis.T.contiguous()
    ids = []
    for _ in range(basis.shape[1]):
        index = residual.square().sum(0).argmax().reshape(1)
        direction = torch.nn.functional.normalize(residual.index_select(1, index), dim=0)
        residual = residual - direction @ (direction.T @ residual)
        ids.append(index)
    return torch.cat(ids)


def fit_cur(matrix, physical_basis, rank, seed):
    torch.manual_seed(seed)
    u, _, v = torch.svd_lowrank(matrix, q=rank + 8, niter=2)
    row_ids = pivots(u[:, :rank])
    column_ids = pivots(physical_basis @ v[:, :rank] if physical_basis is not None else v[:, :rank])
    selected = None if physical_basis is None else physical_basis[column_ids]
    columns = matrix[:, column_ids] if selected is None else matrix @ selected.T
    rows = matrix[row_ids]
    # Least squares intersection factor for C U R. Predict held-out rows using their own C.
    middle = torch.linalg.pinv(columns) @ (matrix @ torch.linalg.pinv(rows))
    return column_ids, selected, middle @ rows


def metrics(truth, approximation, triangular, objective, full_signal):
    diff = truth - approximation
    output_diff = diff @ triangular.T if objective == "input" else diff
    row_error = output_diff.square().sum(1)
    return dict(
        heldout_energy=1 - (diff.square().sum() / truth.square().sum()).item(),
        projection_relative_rms=(row_error.sum() / full_signal.sum()).sqrt().item(),
        projection_p95=(row_error / full_signal.clamp_min(1e-20)).sqrt().quantile(.95).item(),
    )


def compare(train, test, triangular, physical_basis, objective, signal, seed):
    (_, singular, vt), svd_ms, svd_mem = measured(lambda: exact_svd(train))
    results = []
    squared = singular.square()
    for rank in RANKS:
        optimum = squared[:rank].sum()
        common = dict(rank=rank, gap_ratio=(singular[rank] / singular[rank-1]).item(),
                      optimum_energy=(optimum / squared.sum()).item())

        def record(method, k, fit_ms, fit_mem, basis=None, cur=None):
            if cur is None:
                def apply(m):
                    return (m @ basis) @ basis.T
                captured = (train @ basis).square().sum() / optimum
            else:
                ids, selector, right = cur

                def apply(m):
                    return (m[:, ids] if selector is None else m @ selector.T) @ right
                captured = (squared.sum() - (train - apply(train)).square().sum()) / optimum
            prediction, eval_ms, _ = measured(lambda: apply(test))
            results.append(dict(common, method=method, k=k, fit_ms=fit_ms, fit_peak_mib=fit_mem,
                                apply_ms=eval_ms, fraction_of_optimum=captured.item(),
                                **metrics(test, prediction, triangular, objective, signal)))

        record("full_svd", 0, svd_ms, svd_mem, basis=vt[:rank].T)
        torch.manual_seed(seed)
        (_, _, v), elapsed, peak = measured(lambda: torch.svd_lowrank(train, q=rank+8, niter=2))
        record("randomized_svd", 2, elapsed, peak, basis=v[:, :rank])
        cur, elapsed, peak = measured(lambda: fit_cur(train, physical_basis, rank, seed))
        record("cur", 2, elapsed, peak, cur=cur)

        torch.manual_seed(seed)
        q, elapsed, peak = measured(lambda: orth(torch.randn(train.shape[1], rank, device=train.device)))
        for k in range(max(ITERATIONS)+1):
            if k in ITERATIONS:
                record("block_power", k, elapsed, peak, basis=q)
            if k < max(ITERATIONS):
                q, step_ms, step_mem = measured(lambda: orth(train.T @ (train @ q)))
                elapsed += step_ms
                peak = max(peak, step_mem)
    return results, singular.cpu().numpy()


def synthetic_check():
    # For power iteration on D.T @ D each update squares the singular-value ratio.
    torch.manual_seed(7)
    q = orth(torch.randn(32, 32, device="cuda", dtype=torch.float64))
    v = orth(torch.randn(32, 32, device="cuda", dtype=torch.float64))
    sigma = torch.linspace(0.7, 0.1, 32, device="cuda", dtype=torch.float64)
    sigma[0], sigma[1] = 2., 1.6
    matrix = (q * sigma) @ v.T
    x = (v[:, 0] + v[:, 1]) / 2**.5
    output = []
    for k in range(13):
        tangent = ((v[:, 1] @ x) / (v[:, 0] @ x)).abs().item()
        expected = 0.64**k
        assert abs(tangent - expected) < 1e-9
        output.append(dict(k=k, measured_tan_angle=tangent, theory=expected))
        x = torch.nn.functional.normalize(matrix.T @ (matrix @ x), dim=0)
    return output


def save_csv(path, rows):
    partial = path.with_suffix(".partial")
    with partial.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--parity", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision("highest")
    save_csv(args.out / f"synthetic-{args.parity}.csv", synthetic_check())
    model, _ = load_model(Path("/tmp/Ouro-1.4B"), "cuda", torch.bfloat16)
    meta = json.loads((args.run / "traces.json").read_text())
    steps = meta["steps"]
    train_ids = indices_by_article(meta["rows_per_pass"]["calibration"]//steps, steps, 8, 7)
    test_ids = indices_by_article(meta["rows_per_pass"]["test"]//steps, steps, 16, 8)
    np.savez(args.out / f"samples-{args.parity}.npz", calibration=train_ids, test=test_ids)
    for layer in meta["layers"][args.parity::2]:
        path = args.out / f"layer-{layer:02}.csv"
        if path.exists():
            continue
        def read(split, selection):
            arr = np.load(args.run / "traces" / f"{split}-{layer:02}.npy", mmap_mode="r")
            return torch.from_numpy(arr[selection]).cuda()
        training = read("calibration", train_ids)
        testing = read("test", test_ids)
        w = stacked_weight(model.model.layers[layer].mlp)
        # W=U R. For output-aware fits M=Z R.T is isometric to Z W.T;
        # CUR pivots still select real gate/up output channels using U.
        (u, r), qr_ms, _ = measured(lambda: torch.linalg.qr(w, mode="reduced"))
        rows, spectra = [], {}
        for pass_idx in (1, 2, 3):
            signal = (testing[:, pass_idx] @ r.T).square().sum(1)
            for arm in ("direct", "anchored"):
                z = training[:, pass_idx]
                hold = testing[:, pass_idx]
                if arm == "anchored":
                    z, hold = z - training[:, 0], hold - testing[:, 0]
                for objective in ("input", "output"):
                    if objective == "output":
                        (matrix, target), transform_ms, _ = measured(lambda: (z @ r.T, hold @ r.T))
                    else:
                        matrix, target, transform_ms = z, hold, 0.
                    results, spectrum = compare(matrix, target, r, u if objective == "output" else None,
                                                objective, signal, 137 + layer)
                    rows.extend(dict(layer=layer, pass_number=pass_idx+1, arm=arm, objective=objective,
                                     qr_setup_ms=qr_ms, transform_ms=transform_ms, **row) for row in results)
                    spectra[f"pass{pass_idx+1}_{arm}_{objective}"] = spectrum
        np.savez_compressed(args.out / f"spectrum-{layer:02}.npz", **spectra)
        save_csv(path, rows)
        print(f"Completed layer {layer}, {len(rows)} comparisons", flush=True)


if __name__ == "__main__":
    main()
