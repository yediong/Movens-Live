"""Portable fixed-judge configuration; no historical inference paths."""

import json
from paths import ASSETS


def config():
    c = json.loads((ASSETS / "configs/scoring.json").read_text())
    for section, field in [
        ("judge", "local_path"),
        ("judge", "prompt"),
        ("detectors", "calibration"),
    ]:
        c[section][field] = str(ASSETS / c[section][field])
    c["hfd"]["pause_manifest"] = None
    return c
