"""Portable integration of the frozen evaluator; no model generation or GT timing oracle."""

from pathlib import Path
from functools import lru_cache
import sys
import os
import json
import hashlib

PACKAGE = Path(__file__).resolve().parents[1]
CONFIG = json.loads(Path(os.environ["HFD_PORTABLE_CONFIG"]).read_text())
B = PACKAGE / "bench"
D = Path(CONFIG["benchmark"]) / "motion/benchmark"
ROOT = Path(CONFIG["work"]) / "runtime/inputs"
WORK = Path(CONFIG["work"]) / "runtime/qwen"
os.environ.update(
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    MUJOCO_GL="osmesa",
    PYOPENGL_PLATFORM="osmesa",
    LP_NUM_THREADS="2",
    HFD_GMR_ROOT=str(Path(CONFIG["work"]) / "runtime/robot"),
    HFD_GMR_PYTHON=sys.executable,
    HFD_QWEN_PYTHON=CONFIG["qwen_python"],
)
sys.path[:0] = [str(PACKAGE), str(PACKAGE.parent), str(PACKAGE / "vendor/OMG/src")]
FROZEN = B / "artifacts/motion_interaction/frozen_5c04cec"
from hfd_bench.motion_detection import task_rules as rules, preprocess as pre
from hfd_bench.motion_detection import vlm_core as core, vlm_props as props, vlm_listen as listen

from hfd_bench.motion_interaction_model import fixed_rule, resolve_session
from hfd_bench.motion_interaction import (
    task_instances,
    uncertainty_from_caches,
    cluster_sources,
    score_session,
    export_summary,
)

__all__ = [
    "rules",
    "pre",
    "core",
    "props",
    "listen",
    "fixed_rule",
    "resolve_session",
    "task_instances",
    "uncertainty_from_caches",
    "cluster_sources",
    "score_session",
    "export_summary",
]


def read(p):
    return json.loads(Path(p).read_text())


def lines(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".partial")
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2))
    tmp.replace(p)


def writelines(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(y, ensure_ascii=False) + "\n" for y in x))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


@lru_cache(maxsize=48)
def reference(path):
    return rules.load_features_fast(path)


def cap(f, seconds):
    n = min(len(f["times"]), max(3, round(seconds * 50)))
    return dict(
        times=f["times"][:n],
        until=f["until"][:n],
        qpos=f["qpos"][:n],
        groups={g: x[:n] for g, x in f["groups"].items()},
    )
