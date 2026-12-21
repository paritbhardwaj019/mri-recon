"""Run reconstructions in the background and remember their results."""

import hashlib
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version

from mri_engine import reconstruct
from mri_engine.reconstruct import CHECKPOINTS

from . import config, scan_store
from .errors import ApiError

SEED = 0  # the same hidden lines for every method, so comparisons are fair
TRAINED = ("unet", "varnet")

# ponytail: results live in memory and one job runs at a time. Fine for a single-server demo;
# move to a database and a real queue when there are several servers or restarts must not lose jobs.
_jobs = {}
_images = {}
_worker = ThreadPoolExecutor(max_workers=1)


def start(scan_id, speed, method):
    path = scan_store.find(scan_id)
    if method in TRAINED and not (CHECKPOINTS / f"{method}.pt").is_file():
        raise ApiError(409, "MODEL_NOT_READY", f"The {method} model has not been trained yet.")
    job = {"id": f"rec_{uuid.uuid4().hex[:12]}", "status": "queued", "scan_id": scan_id, "speed": speed, "method": method}
    finished = [i for i, j in _jobs.items() if j["status"] in ("completed", "failed")]
    for old in finished[: max(0, len(_jobs) + 1 - config.KEEP_RESULTS)]:
        _jobs.pop(old)
        _images.pop(old, None)
    _jobs[job["id"]] = job
    _worker.submit(_run, job, path)
    return dict(job)


def _run(job, path):
    job["status"] = "running"
    began = time.perf_counter()
    try:
        result = reconstruct(path, job["speed"], job["method"], SEED)
        model = None
        if job["method"] in TRAINED:
            # The engine loads a model once, so restart the API after training a new one.
            model = hashlib.sha256((CHECKPOINTS / f"{job['method']}.pt").read_bytes()).hexdigest()[:12]
        low = result.metrics["ssim"] < config.LOW_SSIM
        _images[job["id"]] = result
        job.update(
            lines_kept=result.kept_lines,
            metrics=result.metrics,
            duration_ms=round(1000 * (time.perf_counter() - began)),
            warnings=[f"Low image quality: SSIM is below {config.LOW_SSIM}."] if low else [],
            trace={"engine_version": version("mri-engine"), "model_version": model, "mask_seed": SEED},
        )
        job["status"] = "completed"  # last, so nobody sees a finished job with missing fields
    except Exception:
        logging.exception("reconstruction %s failed", job["id"])
        job.update(status="failed", error="The reconstruction failed. See the server log.")


def get(job_id):
    if job_id not in _jobs:
        raise ApiError(404, "RECONSTRUCTION_NOT_FOUND", "No reconstruction with this ID.")
    return dict(_jobs[job_id])


def result(job_id):
    job = get(job_id)
    if job["status"] != "completed":
        raise ApiError(409, "NOT_READY", f"This reconstruction is {job['status']}.")
    return job, _images[job_id]
