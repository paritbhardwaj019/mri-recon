"""Train a model: uv run python engine/scripts/train.py engine/configs/unet.yaml

Progress is saved every epoch. Run the same command again to continue after a stop.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from mri_engine.dataset import Slices
from mri_engine.masks import SPEEDS, make_mask
from mri_engine.metrics import score
from mri_engine.models import build
from mri_engine.reconstruct import device as pick_device

DEV_PEOPLE = 8  # training people held back to choose the best epoch, so the validation people stay unseen


def ssim(a, b, peak):
    """Same formula as skimage (7x7 window), but usable as a training loss."""
    blur = lambda x: torch.nn.functional.avg_pool2d(x[:, None], 7, 1)[:, 0]
    c1, c2 = (0.01 * peak[:, None, None]) ** 2, (0.03 * peak[:, None, None]) ** 2
    ma, mb, fix = blur(a), blur(b), 49 / 48
    va, vb, vab = fix * (blur(a * a) - ma**2), fix * (blur(b * b) - mb**2), fix * (blur(a * b) - ma * mb)
    return ((2 * ma * mb + c1) * (2 * vab + c2) / ((ma**2 + mb**2 + c1) * (va + vb + c2))).mean()


def check(model, files):
    """Average score per speed on the held-back people."""
    model.eval()
    results = {speed: [] for speed in SPEEDS}
    with torch.no_grad():
        for path in files:
            kspace, full, recorded = Slices.read(path)
            for speed in SPEEDS:
                mask = make_mask(recorded, speed)
                tile = lambda m, n: torch.from_numpy(np.tile(m, (n, 1))).to(pick_device())
                fast = [
                    model(torch.from_numpy(p * mask).to(pick_device()), tile(mask, len(p)), tile(recorded, len(p)))
                    for p in np.array_split(kspace, 3)
                ]
                results[speed].append(score(full, torch.cat(fast).cpu().numpy()))
    return {s: {k: float(np.mean([r[k] for r in rs])) for k in rs[0]} for s, rs in results.items()}


def main():
    args = argparse.ArgumentParser()
    args.add_argument("config")
    args.add_argument("--data", default="data/raw/multicoil_train")
    args.add_argument("--out", default="checkpoints")
    args.add_argument("--max-files", type=int)
    args.add_argument("--epochs", type=int)
    args = args.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    config["epochs"] = args.epochs or config["epochs"]
    files = sorted(Path(args.data).glob("*01.h5"))[: args.max_files]
    people = sorted({f.name.split("_")[0] for f in files})
    held = set(people[-min(DEV_PEOPLE, len(people) // 2) :])
    train = [f for f in files if f.name.split("_")[0] not in held]
    dev = [f for f in files if f.name.split("_")[0] in held]
    print(f"{len(people) - len(held)} people / {len(train)} scans to train, {len(held)} people / {len(dev)} to check", flush=True)

    torch.manual_seed(0)
    device, method = pick_device(), config["method"]
    model = build(config).to(device)
    data = Slices(train)
    steps = len(train) * 18 // config["batch"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, config["learning_rate"], total_steps=steps * config["epochs"] + 10, pct_start=0.1)
    print(f"{method}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters on {device}", flush=True)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    last, best, start = out / f"{method}.last.pt", -1.0, 0
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=True)
        if saved["config"] != config:
            raise SystemExit(f"{last} was made with different settings. Move it away to start again.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        best, start = saved["best"], saved["epoch"] + 1

    for epoch in range(start, config["epochs"]):
        data.epoch, began, total, count = epoch, time.time(), 0.0, 0
        model.train()
        for batch in DataLoader(data, batch_size=config["batch"], num_workers=2, drop_last=True):
            kspace, mask, recorded, full, peak = (x.to(device) for x in batch)
            fast = model(kspace, mask, recorded)
            # SSIM rewards correct structure, L1 keeps brightness right.
            loss = 1 - ssim(fast, full, peak) + ((fast - full).abs().mean((1, 2)) / peak).mean()
            if not torch.isfinite(loss):
                raise SystemExit(f"loss became {loss.item()} in epoch {epoch}")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total, count = total + loss.detach(), count + 1
            if count % 100 == 0:
                print(f"  epoch {epoch} step {count}/{steps} loss {total.item() / count:.4f} {(time.time() - began) / count:.2f}s/step", flush=True)
        scores = check(model, dev)
        quality = float(np.mean([s["ssim"] for s in scores.values()]))
        row = {"epoch": epoch, "loss": total.item() / count, "seconds": round(time.time() - began), "dev": scores}
        print(json.dumps(row), flush=True)
        with open(out / f"{method}.log.jsonl", "a") as log:
            log.write(json.dumps(row) + "\n")
        if quality > best:
            best = quality
            torch.save({"config": config, "model": model.state_dict(), "epoch": epoch, "dev": scores}, out / f"{method}.pt")
        torch.save({"config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(), "epoch": epoch, "best": best}, last)


if __name__ == "__main__":
    main()
