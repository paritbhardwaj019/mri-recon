import io
import time

import numpy as np
import pytest
from app import config, jobs
from app.main import app
from fastapi.testclient import TestClient
from PIL import Image

SCAN = "2022061203_T201"
pytestmark = pytest.mark.skipif(not (config.SCANS / f"{SCAN}.h5").exists(), reason="M4Raw scans not downloaded")
api = TestClient(app, base_url="http://test/api/v1/")


def code(response):
    return response.status_code, response.json()["error"]["code"]


def wait(job_id):
    for _ in range(300):
        job = api.get(f"reconstructions/{job_id}").json()
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.1)
    raise AssertionError("job did not finish")


@pytest.fixture(scope="module")
def done():
    response = api.post("reconstructions", json={"scan_id": SCAN, "speed": 4})
    assert response.status_code == 202
    return wait(response.json()["id"])


def test_list_scans():
    page = api.get("scans", params={"contrast": "T2", "limit": 5}).json()
    assert page["total"] == 90 and len(page["items"]) == 5
    assert {s["contrast"] for s in page["items"]} == {"T2"}


def test_scan_details():
    scan = api.get(f"scans/{SCAN}").json()
    assert (scan["slices"], scan["coils"], scan["recorded_lines"], scan["contrast"]) == (18, 4, 195, "T2")


def test_finished_reconstruction(done):
    assert done["status"] == "completed" and done["lines_kept"] == 49
    assert done["metrics"]["psnr"] == pytest.approx(26.17, abs=0.01)
    assert done["trace"]["mask_seed"] == 0 and done["trace"]["model_version"] is None


@pytest.mark.parametrize("view", ["full", "fast", "error", "kspace"])
def test_images(done, view):
    response = api.get(f"reconstructions/{done['id']}/slices/9/{view}")
    image = np.array(Image.open(io.BytesIO(response.content)))
    assert response.headers["content-type"] == "image/png"
    assert image.shape == (256, 256) and image.max() > 100


def test_missing_things(done):
    assert code(api.get("scans/2099010101_T101")) == (404, "SCAN_NOT_FOUND")
    assert code(api.get("scans/..%5C..%5Csecret")) == (404, "SCAN_NOT_FOUND")
    assert code(api.post("reconstructions", json={"scan_id": "../x", "speed": 4})) == (404, "SCAN_NOT_FOUND")
    assert code(api.get("reconstructions/rec_nope")) == (404, "RECONSTRUCTION_NOT_FOUND")
    assert code(api.get(f"reconstructions/{done['id']}/slices/18/full")) == (404, "SLICE_NOT_FOUND")
    assert code(api.get("nothing-here")) == (404, "HTTP_ERROR")


@pytest.mark.parametrize("change", [{"speed": 5}, {"method": "magic"}, {"sped": 4}, {"scan_id": None}])
def test_bad_input(change):
    body = {"scan_id": SCAN, "speed": 4} | change
    assert code(api.post("reconstructions", json=body)) == (422, "INVALID_INPUT")


def test_image_before_the_job_finishes(monkeypatch):
    monkeypatch.setitem(jobs._jobs, "rec_slow", {"id": "rec_slow", "status": "running"})
    assert code(api.get("reconstructions/rec_slow/slices/0/full")) == (409, "NOT_READY")


def test_untrained_model(monkeypatch, tmp_path):
    monkeypatch.setattr(jobs, "CHECKPOINTS", tmp_path)
    body = {"scan_id": SCAN, "speed": 4, "method": "varnet"}
    assert code(api.post("reconstructions", json=body)) == (409, "MODEL_NOT_READY")


def test_a_crash_is_reported_without_leaking_details(monkeypatch):
    def crash(*args):
        raise RuntimeError("secret path")

    monkeypatch.setattr(jobs, "reconstruct", crash)
    job = wait(api.post("reconstructions", json={"scan_id": SCAN, "speed": 4}).json()["id"])
    assert job["status"] == "failed" and "secret" not in job["error"]


def test_old_results_are_dropped(monkeypatch, done):
    monkeypatch.setattr(config, "KEEP_RESULTS", 1)
    new = wait(api.post("reconstructions", json={"scan_id": SCAN, "speed": 10}).json()["id"])
    assert new["status"] == "completed"
    assert code(api.get(f"reconstructions/{done['id']}")) == (404, "RECONSTRUCTION_NOT_FOUND")
