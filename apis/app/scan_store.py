"""Find scan files and read their details."""

import re

import h5py
from mri_engine.masks import recorded_lines

from . import config
from .errors import ApiError

NAME = re.compile(r"^\d+_(T1|T2|FLAIR)(\d{2})$")


def all_scans():
    found = []
    for path in sorted(config.SCANS.glob("*.h5")):
        if match := NAME.match(path.stem):
            found.append({"id": path.stem, "contrast": match[1], "repetition": int(match[2])})
    return found


def find(scan_id):
    # The pattern allows only digits and letters, so an ID can never point outside the scan folder.
    path = config.SCANS / f"{scan_id}.h5"
    if not NAME.match(scan_id) or not path.is_file():
        raise ApiError(404, "SCAN_NOT_FOUND", "No scan with this ID.")
    return path


def details(scan_id):
    path = find(scan_id)
    with h5py.File(path, "r") as scan:
        slices, coils, height, width = scan["kspace"].shape
        lines = int(recorded_lines(scan["kspace"][:]).sum())
    _, name = scan_id.split("_")
    return {"id": scan_id, "contrast": name[:-2], "repetition": int(name[-2:]), "slices": slices,
            "coils": coils, "width": width, "height": height, "recorded_lines": lines}


def slice_kspace(scan_id, index):
    with h5py.File(find(scan_id), "r") as scan:
        return scan["kspace"][index]
