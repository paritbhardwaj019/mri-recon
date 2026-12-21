# MRI reconstruction: faster scans, rebuilt with and without AI

An MRI scanner builds a picture by recording raw measurements (k-space) one line at a time, and every line costs time. This project skips lines to simulate a **4x, 8x and 10x faster scan**, then rebuilds the image four ways and measures how close each gets to the full scan:

| Method | What it does |
|---|---|
| **Zero-filled** | Fills the missing lines with zeros. The baseline: what you get with no cleverness. |
| **Compressed sensing** | Classic maths, no AI. Looks for the smoothest image that still matches the lines we kept (total variation, solved with FISTA). |
| **U-Net** | A neural network that takes the blurry zero-filled image and cleans it up. |
| **VarNet** | A neural network that alternates between "clean up the image" and "put back the lines we actually measured", 6 times. |

It runs on real raw scanner data, is trained on a laptop, and comes with a REST API and a website to compare the results side by side.

## Results

Tested on **90 scans from 30 people the models never saw** (T1, T2 and FLAIR; same skipped lines for every method). PSNR in dB, higher is better.

| Speed | Zero-filled | Compressed sensing | U-Net | VarNet |
|---|---|---|---|---|
| 4x  | 25.83 | 27.58 | 30.53 | **31.44** |
| 8x  | 23.22 | 24.28 | 28.74 | **29.45** |
| 10x | 22.76 | 23.43 | 28.21 | **28.88** |

| Speed | Zero-filled | Compressed sensing | U-Net | VarNet |
|---|---|---|---|---|
| SSIM at 4x  | 0.619 | 0.662 | 0.764 | **0.779** |
| SSIM at 8x  | 0.488 | 0.517 | 0.721 | **0.733** |
| SSIM at 10x | 0.461 | 0.481 | 0.708 | **0.720** |

- VarNet scored highest on **270 of 270** scan-and-speed pairs, against every other method.
- A 10x faster scan rebuilt by VarNet (28.9 dB) is better than a 4x faster scan with no AI (25.8 dB).
- Full tables per contrast, with spread between scans: [`reports/results.md`](reports/results.md). Every score per scan: [`reports/results.csv`](reports/results.csv).

The five worst VarNet results, so the weak cases are visible too (columns: full scan, the four methods, then their errors at 3x brightness):

![Five worst VarNet cases](reports/worst.png)

## Data

[M4Raw](https://doi.org/10.1038/s41597-023-02181-4) (Lyu et al., *Scientific Data*, 2023), a public dataset of raw multi-coil brain k-space, licensed **CC BY 4.0**.

- 183 healthy volunteers, scanned on a **0.3 T low-field** scanner with **4 receiver coils**
- T1, T2 and FLAIR contrasts, 18 slices of 256 × 256 per scan, several repeats of each
- Downloaded from the [Hugging Face copy](https://huggingface.co/datasets/mylyu/M4Raw_brain) (original on [Zenodo](https://doi.org/10.5281/zenodo.8056074)); every file checked against its published SHA-256

How it was split (**by person, never by scan**, so nobody in the test set was seen in training):

| Part | People | Scans used | Used for |
|---|---|---|---|
| Training | 120 | 360 (first repeat of T1, T2, FLAIR) = 6,480 slices | Teaching the models |
| Development | 8 | 24 | Choosing the best training round |
| Test (M4Raw "validation") | 30 | 90 | The results above, run once at the end |

## How it was trained

**Skipped lines (the mask).** Each scan records 195 lines (198 for FLAIR). A faster scan keeps a fully sampled block in the centre (32% of the kept lines, where most of the picture lives) plus random lines further out: 49, 24 and 20 lines at 4x, 8x and 10x. During training **every slice gets a new random mask at a random speed**, so one model handles all three speeds. Testing uses a fixed seed, so every method sees exactly the same lines.

**Loss.** For each slice, compared with the full scan:

```
loss = (1 − SSIM) + L1 / peak
```

- `1 − SSIM` rewards the right structure: edges, textures, contrast. It uses a 7×7 window and matches scikit-image's SSIM to 5 decimal places, so training optimises the same number we report.
- `L1 / peak` (mean absolute error divided by the scan's brightest value) keeps overall brightness right and makes the loss comparable across scans.

**Settings.**

| | U-Net | VarNet |
|---|---|---|
| Parameters | 7.8 M | 6.5 M |
| Shape | 4 levels, 32 channels | 6 rounds, each a 4-level U-Net with 12 channels, plus a learned data-consistency weight |
| Input | Coil-combined zero-filled image (normalised), predicts a correction | Raw multi-coil k-space; coil sensitivities estimated from the centre lines |
| Batch size | 8 | 2 |
| Rounds (epochs) | 8 | 6 |
| Steps per round | 810 | 3,240 |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4 | same |
| Learning-rate schedule | One-cycle (10% warm-up) | same |
| Gradient clipping | 1.0 | same |
| Time per round | ~14 min | ~38 min |
| Total training time | 1 h 49 min | 3 h 52 min |

After every round the model is scored on the 8 development people, and the round with the best average SSIM is kept as `checkpoints/<model>.pt`. Training stops if the loss stops being a finite number, and it can resume from `checkpoints/<model>.last.pt`.

**Loss and development PSNR per round** (development PSNR at 4x / 8x / 10x):

| Round | U-Net loss | U-Net PSNR | VarNet loss | VarNet PSNR |
|---|---|---|---|---|
| 1 | 0.367 | 29.2 / 27.4 / 26.7 | 0.333 | 30.8 / 28.3 / 27.5 |
| 2 | 0.320 | 30.0 / 28.1 / 27.4 | 0.300 | 31.2 / 29.0 / 28.3 |
| 3 | 0.311 | 30.2 / 28.3 / 27.6 | 0.293 | 31.4 / 29.2 / 28.5 |
| 4 | 0.305 | 30.3 / 28.5 / 27.9 | 0.286 | 31.4 / 29.4 / 28.8 |
| 5 | 0.302 | 30.6 / 28.7 / 28.1 | 0.283 | 31.6 / 29.6 / 29.0 |
| 6 | 0.299 | 30.5 / 28.7 / 28.2 | 0.281 | 31.6 / 29.6 / 29.0 |
| 7 | 0.296 | 30.6 / 28.8 / 28.3 | | |
| 8 | 0.295 | 30.7 / 28.9 / 28.4 | | |

Both were still improving slowly at the end, so more rounds would likely help a little.

## Environment

| | |
|---|---|
| Machine | MacBook, Apple M3, 16 GB memory (no rented GPU) |
| GPU backend | PyTorch MPS (Apple's Metal); also runs on CUDA or CPU |
| OS | macOS 26.7 |
| Python | 3.14.6, managed with [uv](https://docs.astral.sh/uv/) |
| PyTorch | 2.16.0 |
| Memory used | ~3.5 GB GPU (U-Net), ~2.4 GB (VarNet), ~4.6 GB RAM in total |
| API | FastAPI + Uvicorn |
| Website | Next.js 16, React 19, TanStack Query, Tailwind CSS 4 |

## Project layout

```
engine/    The maths and the models: masks, FFT, metrics, compressed sensing, U-Net, VarNet,
           training (scripts/train.py) and evaluation (scripts/evaluate.py)
apis/      FastAPI server at /api/v1: list scans, start a reconstruction, fetch result images
frontend/  Next.js website: pick a scan, compare all four methods slice by slice
scripts/   check_data.py verifies the downloaded files
reports/   Results from the last evaluation
data/raw/  M4Raw files (not in git, ~7 GB)
checkpoints/  Trained models and training logs
```

## Run it yourself

Needs [uv](https://docs.astral.sh/uv/), Node.js 20+, and about 8 GB of free disk.

```bash
# 1. Install
uv sync

# 2. Download the data (~4.4 GB training, ~2.8 GB test)
uvx --from huggingface_hub hf download mylyu/M4Raw_brain --repo-type dataset \
  --include "multicoil_train/*" "multicoil_val/*" "SHA256SUMS" "metadata/*" --local-dir data/raw
uv run python scripts/check_data.py

# 3. Train (from the project folder; ~2 h and ~4 h on an M3)
uv run python engine/scripts/train.py engine/configs/unet.yaml
uv run python engine/scripts/train.py engine/configs/varnet.yaml

# 4. Compare all methods on the test people (~50 min) -> reports/
uv run python engine/scripts/evaluate.py

# 5. Tests (32: engine maths, models and API)
uv run pytest

# 6. Start the API, then the website
uv run uvicorn --app-dir apis app.main:app --port 8000
cd frontend && npm install && npm run dev        # http://localhost:3000
```

The API's interactive docs are at http://127.0.0.1:8000/docs. Restart the API after training a new model; it loads each model once.

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/api/v1/scans?contrast=&limit=&offset=` | List test scans |
| GET | `/api/v1/scans/{scan_id}` | Slices, coils, size, recorded lines |
| POST | `/api/v1/reconstructions` | `{"scan_id", "speed": 4\|8\|10, "method"}` → starts a job (202) |
| GET | `/api/v1/reconstructions/{id}` | Status, PSNR / SSIM / NMSE, time taken, trace |
| GET | `/api/v1/reconstructions/{id}/slices/{index}/{view}` | PNG of `full`, `fast`, `error` or `kspace` |

Every error has the same shape: `{"error": {"code": "...", "message": "..."}}`. Every result carries a `trace` (engine version, a hash of the model file, mask seed) so it can be reproduced exactly.

## Limits

- **Healthy volunteers only.** No tumours, strokes or other disease, so there is no evidence the models keep real abnormalities instead of smoothing them away.
- **One low-field scanner.** Results may not carry over to 1.5 T / 3 T machines or other vendors.
- **Small dataset** for deep learning: 120 training people.
- **SSIM may flatter the AI** a little: the models also learn to remove the background noise that the "full" reference still contains.
- **Simplified VarNet:** coil sensitivities are estimated once from the centre lines, without the learned refinement in the original paper.
- **For research, not a medical device.** Do not use it to diagnose or treat anyone.

## Credits

- Data: Lyu, M. et al. *M4Raw: A multi-contrast, multi-repetition, multi-channel MRI k-space dataset for low-field MRI research.* Scientific Data 10, 264 (2023). CC BY 4.0.
- U-Net: Ronneberger et al., 2015. End-to-end VarNet: Sriram et al., 2020. Conventions follow [fastMRI](https://github.com/facebookresearch/fastMRI).
