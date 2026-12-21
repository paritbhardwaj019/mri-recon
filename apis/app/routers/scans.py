from typing import Annotated

from fastapi import APIRouter, Query

from .. import scan_store
from ..schemas import Contrast, ScanDetail, ScanList

router = APIRouter(prefix="/scans", tags=["scans"])


@router.get("", response_model=ScanList)
def list_scans(
    contrast: Contrast | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    scans = [s for s in scan_store.all_scans() if contrast in (None, s["contrast"])]
    return {"items": scans[offset : offset + limit], "total": len(scans)}


@router.get("/{scan_id}", response_model=ScanDetail)
def get_scan(scan_id: str):
    return scan_store.details(scan_id)
