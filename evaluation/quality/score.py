"""Score full G1 streams on the 2,112 fixed Movens-Duplex motion windows."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np
import quality

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from hfd_bench.motion_io import validate_qpos
from tools.canonical_pack_math import fill_stream, npz


def prediction(folder, session, joint_names):
    sid = session["case_id"]
    path = folder / (sid + ".npz")
    if not path.is_file():
        path = folder / "sessions" / sid / "prediction_qpos.npz"
    with np.load(path, allow_pickle=False) as z:
        if str(z["layout"]) != "xyz_wxyz_native29":
            raise ValueError(f"{sid} requires native G1 qpos order")
        if "joint_names" in z and not np.array_equal(joint_names, z["joint_names"]):
            raise ValueError(f"{sid} joint order mismatch")
        q = validate_qpos(z["qpos_36"])
        fps = float(z["fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"{sid} has invalid FPS")
    frames = math.ceil(session["motion_frames_50hz"] / 50 * fps - 1e-8)
    if len(q) != frames:
        raise ValueError(f"{sid} requires {frames} frames at {fps} FPS")
    return q, fps


def pack(folder, output, benchmark):
    quality.verify_files(benchmark)
    sessions = quality.rows(benchmark / "motion/manifest.jsonl")
    windows = quality.rows(benchmark / "quality/windows.jsonl")
    if (
        len({r["case_id"] for r in sessions}) != 1024
        or len(sessions) != 1024
        or len(windows) != 2112
    ):
        raise ValueError("Expected 1,024 streams and 2,112 windows")
    by_case = defaultdict(list)
    for i, row in enumerate(windows):
        by_case[row["case_id"]].append((i, row))
    with np.load(benchmark / "quality/reference_qpos.npz", allow_pickle=False) as z:
        meta = {k: z[k] for k in z.files if k != "qpos_36"}
    if meta["sample_id"].tolist() != [r["event_id"] for r in windows]:
        raise ValueError("Incorrect window order")

    generated = np.empty((*meta["valid"].shape, 36), dtype=np.float32)
    for session in sessions:
        q, fps = prediction(folder, session, meta["joint_names"])
        fill_stream(q, fps, by_case.pop(session["case_id"], []), generated, meta["lengths"])
    if by_case:
        raise ValueError("Unassigned motion windows")
    npz(output, qpos_36=generated, **meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("data/bench"))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pack-only", action="store_true")
    args = parser.parse_args()
    if not args.pack_only and not args.assets:
        parser.error("Pass --assets or use --pack-only")
    target = args.output.resolve() / "generated_qpos.npz"
    benchmark = args.benchmark.expanduser().resolve()
    pack(args.source, target, benchmark)
    print("Packed 2,112 windows in", target, flush=True)
    if args.pack_only:
        return
    if not (benchmark / "quality/conditions.npz").is_file():
        parser.error(f"Missing {benchmark}/quality/conditions.npz")
    quality.bootstrap()
    assets = quality.check_assets(args.assets)
    quality.setup_official_runtime()
    result = quality.bridge(assets).evaluate(
        target,
        benchmark / "quality/reference_qpos.npz",
        benchmark / "quality/conditions.npz",
        target.parent / "scores",
        tracker_mode="run",
        device=args.device,
    )
    if result.get("status") != "complete":
        raise SystemExit("Scorer did not finish. Inspect scores/motion_quality.json")
    paper = dict(result["metrics"])
    if len(paper) != 14 or not all(v is not None and np.isfinite(v) for v in paper.values()):
        raise ValueError("Incomplete motion quality metrics")
    paper["FID"] /= 100
    paper["C-Slide"] /= 10
    quality.write(
        target.parent / "paper_quality.json", dict(sessions=1024, windows=2112, metrics=paper)
    )
    print(json.dumps(paper, indent=2))


if __name__ == "__main__":
    main()
