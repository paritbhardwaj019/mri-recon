"""Verify M4Raw files: SHA-256 for all, and rebuild one image from raw k-space.
Run: uv run --with h5py --with numpy scripts/check_data.py"""
import hashlib, pathlib
import h5py, numpy as np

root = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"
sums = dict(reversed(l.split(maxsplit=1)) for l in (root / "SHA256SUMS").read_text().splitlines() if l.strip())
sums = {k.strip().lstrip("*").removeprefix("./"): v for k, v in sums.items()}
files = sorted((root / "multicoil_val").glob("*.h5"))
expected = {k for k in sums if k.startswith("multicoil_val/") and k.endswith(".h5")}
assert {f"multicoil_val/{f.name}" for f in files} == expected, f"have {len(files)}, expected {len(expected)}"
for f in files:
    assert hashlib.sha256(f.read_bytes()).hexdigest() == sums[f"multicoil_val/{f.name}"], f"corrupt: {f.name}"
print(f"{len(files)} files, {len({f.name.split('_')[0] for f in files})} scan ids, checksums OK")

f = next(f for f in files if "_T2" in f.name)
with h5py.File(f) as h:
    k, want = h["kspace"][:], h["reconstruction_rss"][:]
ax = (-2, -1)
img = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, axes=ax), axes=ax, norm="ortho"), axes=ax)
got = np.sqrt((np.abs(img) ** 2).sum(1))
err = np.linalg.norm(got - want) / np.linalg.norm(want)
lines = int((np.abs(k).sum((0, 1, 2)) > 0).sum())
print(f"{f.name}: kspace {k.shape}, {lines} recorded lines, rebuild error {err:.2e}")
assert err < 1e-3
