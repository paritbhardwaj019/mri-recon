import io

import numpy as np
from fastapi import APIRouter, Response
from PIL import Image

from .. import jobs, scan_store
from ..errors import ApiError
from ..schemas import NewReconstruction, Reconstruction, View

router = APIRouter(prefix="/reconstructions", tags=["reconstructions"])


@router.post("", status_code=202, response_model=Reconstruction)
def start_reconstruction(body: NewReconstruction):
    return jobs.start(body.scan_id, body.speed, body.method)


@router.get("/{job_id}", response_model=Reconstruction)
def get_reconstruction(job_id: str):
    return jobs.get(job_id)


@router.get("/{job_id}/slices/{index}/{view}", response_class=Response, responses={200: {"content": {"image/png": {}}}})
def get_image(job_id: str, index: int, view: View):
    job, result = jobs.result(job_id)
    if not 0 <= index < len(result.full):
        raise ApiError(404, "SLICE_NOT_FOUND", f"Slices go from 0 to {len(result.full) - 1}.")

    # Full, fast and error share one brightness scale, so a dimmer image really is dimmer.
    white = np.percentile(result.full[index], 99.7)
    if view == "kspace":
        # Log scale: the centre is thousands of times stronger than the edges.
        picture = np.log1p(np.abs(scan_store.slice_kspace(job["scan_id"], index)).sum(0)) * result.mask
        white = picture.max()
    else:
        picture = {"full": result.full, "fast": result.fast, "error": 3 * result.error}[view][index]
    pixels = (255 * np.clip(picture / max(white, 1e-12), 0, 1)).astype(np.uint8)
    png = io.BytesIO()
    Image.fromarray(pixels).save(png, "PNG")
    # A finished result never changes, so the browser may keep its images.
    return Response(png.getvalue(), media_type="image/png", headers={"Cache-Control": "private, max-age=3600, immutable"})
