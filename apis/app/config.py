"""Settings. Override with environment variables."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Only people no model was trained on, so the demo never shows an AI its own training data.
SCANS = Path(os.environ.get("MRI_SCANS", ROOT / "data/raw/multicoil_val"))
KEEP_RESULTS = 20  # each finished result holds about 14 MB of images in memory
LOW_SSIM = 0.6  # below this we warn the viewer; a demo threshold, not a clinical one
