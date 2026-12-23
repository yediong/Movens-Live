"""Paths come from one explicit, portable evaluation configuration."""

import json
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))
config_file = Path(os.environ.get("HFD_EVAL_CONFIG", BASE / "config.example.json")).resolve()
CFG = json.loads(config_file.read_text()) if config_file.exists() else {}


def resolve(value):
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (config_file.parent / p).resolve()


if not config_file.is_file():
    raise FileNotFoundError(config_file)
CFG.setdefault("runs", {"candidate": "../../outputs/speech"})
CFG["runs"] = {k: str(resolve(v)) for k, v in CFG["runs"].items()}
WORK = resolve(CFG.get("work_dir", "../evaluation_output"))
ASSETS = resolve(CFG.get("assets_root", "upstream"))
os.environ["HFD_METRIC_ASSETS_ROOT"] = str(ASSETS)
GPU_LOCK = resolve(CFG.get("gpu_lock", str(WORK.parent / ".gpu_evaluation.lock")))
MANIFEST = resolve(CFG.get("manifest", "../../data/bench/speech/manifest.jsonl"))
REFERENCES = resolve(CFG.get("references", "../../data/bench/references/speech.jsonl"))
