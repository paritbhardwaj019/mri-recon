from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from mri_engine import SPEEDS, reconstruct
from mri_engine.fft import combine_coils, image_to_kspace, kspace_to_image
from mri_engine.masks import make_mask
from mri_engine.metrics import score
from mri_engine.models import build, ops

SCAN = Path(__file__).parents[2] / "data/raw/multicoil_val/2022061203_T201.h5"
needs_scan = pytest.mark.skipif(not SCAN.exists(), reason=f"M4Raw scan not downloaded: {SCAN}")

# Same layout as the real T1/T2 files: lines 30 to 224 of 256 were recorded.
RECORDED = np.zeros(256, dtype=bool)
RECORDED[30:225] = True


def test_fft_round_trip():
    rng = np.random.default_rng(0)
    image = rng.normal(size=(2, 16, 16)) + 1j * rng.normal(size=(2, 16, 16))
    np.testing.assert_allclose(kspace_to_image(image_to_kspace(image)), image, atol=1e-12)


def test_flat_image_lands_on_the_kspace_centre():
    kspace = image_to_kspace(np.ones((16, 16)))
    assert kspace[8, 8] == pytest.approx(16)
    assert np.count_nonzero(np.abs(kspace) > 1e-9) == 1


@needs_scan
def test_full_rebuild_matches_the_file():
    with h5py.File(SCAN) as scan:
        kspace, expected = scan["kspace"][:], scan["reconstruction_rss"][:]
    rebuilt = combine_coils(kspace_to_image(kspace))
    assert np.linalg.norm(rebuilt - expected) / np.linalg.norm(expected) < 1e-5


@pytest.mark.parametrize(("speed", "kept", "centre"), [(4, 49, 16), (8, 24, 8), (10, 20, 6)])
def test_mask(speed, kept, centre):
    mask = make_mask(RECORDED, speed, seed=1)
    assert mask.sum() == kept
    assert not np.any(mask & ~RECORDED)
    assert mask[128 - centre // 2 : 128 + centre // 2].all()
    np.testing.assert_array_equal(mask, make_mask(RECORDED, speed, seed=1))
    assert not np.array_equal(mask, make_mask(RECORDED, speed, seed=2))


def test_invalid_speed():
    with pytest.raises(ValueError, match="speed"):
        make_mask(RECORDED, 5)


def test_invalid_method():
    with pytest.raises(ValueError, match="method"):
        reconstruct(SCAN, 4, method="magic")


def test_metrics_on_identical_images():
    volume = np.random.default_rng(0).random((2, 16, 16))
    assert score(volume, volume) == {"psnr": float("inf"), "ssim": pytest.approx(1), "nmse": 0}


def test_metrics_on_a_known_case():
    # Flat 1.0 against flat 0.9: MSE 0.01 gives 20 dB and NMSE 0.01. With no texture,
    # SSIM is only its brightness term: (2*1*0.9 + c) / (1 + 0.81 + c), with c = 0.01**2.
    result = score(np.ones((2, 16, 16)), np.full((2, 16, 16), 0.9))
    assert result["psnr"] == pytest.approx(20)
    assert result["nmse"] == pytest.approx(0.01)
    assert result["ssim"] == pytest.approx(1.8001 / 1.8101)


@needs_scan
def test_reconstruct_real_scan():
    results = [reconstruct(SCAN, speed, seed=3) for speed in SPEEDS]
    assert [r.kept_lines for r in results] == [49, 24, 20]
    for r in results:
        assert r.recorded_lines == 195
        assert r.full.shape == r.fast.shape == r.error.shape == (18, 256, 256)
        np.testing.assert_array_equal(r.error, np.abs(r.full - r.fast))
        assert (r.method, r.seed) == ("zero_filled", 3)
    # A faster scan has less data, so 4x must beat 10x.
    assert results[0].metrics["psnr"] > results[-1].metrics["psnr"]
    assert results[0].metrics["ssim"] > results[-1].metrics["ssim"]
    assert results[0].metrics["nmse"] < results[-1].metrics["nmse"]


def test_torch_maths_matches_numpy():
    rng = np.random.default_rng(0)
    kspace = (rng.normal(size=(2, 4, 32, 32)) + 1j * rng.normal(size=(2, 4, 32, 32))).astype(np.complex64)
    ours = ops.rss(ops.to_image(torch.from_numpy(kspace))).numpy()
    np.testing.assert_allclose(ours, combine_coils(kspace_to_image(kspace)), rtol=1e-4)
    back = ops.to_kspace(ops.to_image(torch.from_numpy(kspace))).numpy()
    np.testing.assert_allclose(back, kspace, atol=1e-5)


def test_centre_lines_stops_at_the_first_gap():
    mask = torch.tensor([[1, 0, 1, 1, 1, 1, 0, 1]], dtype=torch.bool)
    assert ops.centre_lines(mask).tolist() == [[0, 0, 1, 1, 1, 1, 0, 0]]


@pytest.mark.parametrize("method", ["unet", "varnet"])
def test_untrained_model_returns_the_zero_filled_image(method):
    # Corrections start at zero, so any later change is something the model learned.
    torch.manual_seed(0)
    mask = torch.from_numpy(np.stack([make_mask(RECORDED, 4), make_mask(RECORDED, 8)]))
    recorded = torch.from_numpy(np.stack([RECORDED] * 2))
    kspace = torch.randn(2, 4, 256, 256, dtype=torch.complex64) * mask[:, None, None, :]
    model = build({"method": method, "model": {"channels": 4, "depth": 2}})
    output = model(kspace, mask, recorded)
    torch.testing.assert_close(output, ops.rss(ops.to_image(kspace)), rtol=1e-3, atol=1e-3)
    output.mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@needs_scan
def test_compressed_sensing_beats_zero_filled():
    plain, classical = (reconstruct(SCAN, 4, method=m) for m in ("zero_filled", "compressed_sensing"))
    assert classical.metrics["psnr"] > plain.metrics["psnr"]
