"""Join contiguous prompt shards without changing their order or decode batch size."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("parts", nargs="+", type=Path)
    args = parser.parse_args()
    args.dest.mkdir()
    target = args.dest / "traces"
    target.mkdir()
    metadata = [json.loads((p / "traces.json").read_text()) for p in args.parts]
    configs = [{k: v for k, v in m.items() if k != "rows_per_pass"} for m in metadata]
    assert all(c == configs[0] for c in configs)
    prompts = [json.loads((p / "prompts.json").read_text()) for p in args.parts]
    combined = {split: [row for part in prompts for row in part[split]] for split in prompts[0]}
    ids = [r["article_sha256"] for rows in combined.values() for r in rows]
    assert len(set(ids)) == len(ids)
    counts = {s: len(rows) * metadata[0]["steps"] for s, rows in combined.items()}
    for split, total in counts.items():
        for layer in metadata[0]["layers"]:
            name = f"{split}-{layer:02}.npy"
            arrays = [np.load(p / "traces" / name, mmap_mode="r") for p in args.parts]
            output = np.lib.format.open_memmap(target / name, mode="w+", dtype=arrays[0].dtype,
                                                shape=(total, *arrays[0].shape[1:]))
            offset = 0
            for index, a in enumerate(arrays):
                assert len(a) == metadata[index]["rows_per_pass"][split]
                output[offset:offset+len(a)] = a
                offset += len(a)
            assert offset == total
            output.flush()
            del output
    (args.dest / "prompts.json").write_text(json.dumps(combined))
    (args.dest / "traces.json").write_text(json.dumps(dict(configs[0], rows_per_pass=counts), indent=2))
    print("Merged trace rows per pass", counts, flush=True)


if __name__ == "__main__":
    main()
