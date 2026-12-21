"""Compare every method on people no model was trained on: uv run python engine/scripts/evaluate.py

Writes results.csv (every score), results.md (averages and worst cases) and worst.png to reports/.
All methods get exactly the same hidden lines, so the comparison is fair.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from skimage.io import imsave

from mri_engine import SPEEDS, reconstruct
from mri_engine.reconstruct import METHODS


def picture(path, speed):
    """One row: full scan, each method, then each method's error (3x brighter) on the middle slice."""
    results = [reconstruct(path, speed, m) for m in METHODS]
    middle = len(results[0].full) // 2
    peak = results[0].full[middle].max()
    images = [results[0].full] + [r.fast for r in results] + [3 * r.error for r in results]
    return np.hstack([np.clip(i[middle] / peak, 0, 1) for i in images])


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--data", default="data/raw/multicoil_val")
    args.add_argument("--out", default="reports")
    args.add_argument("--max-files", type=int)
    args = args.parse_args()
    files = sorted(Path(args.data).glob("*01.h5"))[: args.max_files]
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    rows = []
    for n, path in enumerate(files, 1):
        for speed in SPEEDS:
            for method in METHODS:
                result = reconstruct(path, speed, method)
                contrast = path.stem.split("_")[1][:-2]
                rows.append({"scan": path.stem, "contrast": contrast, "speed": speed, "method": method, **result.metrics})
        print(f"{n}/{len(files)} {path.stem}", flush=True)
    with open(out / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)

    groups, by_scan = defaultdict(list), defaultdict(dict)
    for r in rows:
        groups[r["contrast"], r["speed"], r["method"]].append(r)
        groups["All", r["speed"], r["method"]].append(r)
        by_scan[r["scan"], r["speed"]][r["method"]] = r
    people = len({f.stem.split("_")[0] for f in files})
    text = [f"# Results on {len(files)} scans from {people} people not used in training\n",
            "Average ± spread between scans. Higher PSNR and SSIM are better, lower NMSE is better.\n"]
    for contrast in sorted({k[0] for k in groups}):
        text += [f"\n## {contrast}\n", "| Speed | Method | PSNR (dB) | SSIM | NMSE |", "|---|---|---|---|---|"]
        for speed in SPEEDS:
            for method in METHODS:
                g = groups[contrast, speed, method]
                stat = lambda k, d: f"{np.mean([r[k] for r in g]):.{d}f} ± {np.std([r[k] for r in g]):.{d}f}"
                text.append(f"| {speed}x | {method} | {stat('psnr', 2)} | {stat('ssim', 3)} | {stat('nmse', 3)} |")

    text += ["\n## How often VarNet wins (by PSNR)\n", "| Against | Scans won |", "|---|---|"]
    for other in METHODS[:-1]:
        wins = sum(s["varnet"]["psnr"] > s[other]["psnr"] for s in by_scan.values())
        text.append(f"| {other} | {wins} of {len(by_scan)} |")

    worst = sorted(by_scan, key=lambda k: by_scan[k]["varnet"]["ssim"])[:5]
    text += ["\n## Five worst VarNet results (by SSIM)\n", "| Scan | Speed | PSNR | SSIM |", "|---|---|---|---|"]
    text += [f"| {s} | {v}x | {by_scan[s, v]['varnet']['psnr']:.2f} | {by_scan[s, v]['varnet']['ssim']:.3f} |" for s, v in worst]
    text.append(f"\nworst.png shows these five, top to bottom. Columns: full scan, {', '.join(METHODS)}, then their errors (3x brighter).")
    imsave(out / "worst.png", (255 * np.vstack([picture(Path(args.data) / f"{s}.h5", v) for s, v in worst])).astype(np.uint8))
    (out / "results.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
