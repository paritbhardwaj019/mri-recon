"""The exact shape of every request and response."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

Contrast = Literal["T1", "T2", "FLAIR"]
Method = Literal["zero_filled", "compressed_sensing", "unet", "varnet"]
View = Literal["full", "fast", "error", "kspace"]


class Scan(BaseModel):
    id: str
    contrast: Contrast
    repetition: int


class ScanList(BaseModel):
    items: list[Scan]
    total: int


class ScanDetail(Scan):
    slices: int
    coils: int
    width: int
    height: int
    recorded_lines: int


class NewReconstruction(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelled field is an error, not silently ignored

    scan_id: str
    speed: Literal[4, 8, 10]
    method: Method = "zero_filled"


class Metrics(BaseModel):
    psnr: float
    ssim: float
    nmse: float


class Trace(BaseModel):
    """Enough to recreate this exact result later."""

    engine_version: str
    model_version: str | None
    mask_seed: int


class Reconstruction(BaseModel):
    id: str
    status: Literal["queued", "running", "completed", "failed"]
    scan_id: str
    speed: int
    method: Method
    lines_kept: int | None = None
    metrics: Metrics | None = None
    duration_ms: int | None = None
    warnings: list[str] = []
    trace: Trace | None = None
    error: str | None = None
