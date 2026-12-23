#!/usr/bin/env python3
"""Movens-Duplex motion interaction evaluation."""

from pathlib import Path
import argparse
import json
import os
import sys
import hashlib
import tarfile
import shutil
import subprocess
import math

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".partial")
    tmp.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


from functools import lru_cache


@lru_cache(maxsize=2)
def session_index(benchmark):
    path = Path(benchmark) / "motion/benchmark/session_index.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Supply a local Movens-Duplex Bench directory.")
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    records = {r["case_id"]: r for r in rows}
    if len(rows) != 1024 or len(records) != 1024:
        raise ValueError("Expected 1,024 distinct motion sessions")
    return records


def verify(benchmark):
    root = Path(benchmark)
    records = session_index(root)
    windows = (root / "quality/windows.jsonl").read_text().splitlines()
    sessions = [
        json.loads(x) for x in (root / "motion/benchmark/sessions.jsonl").read_text().splitlines()
    ]
    events = [
        json.loads(x) for x in (root / "motion/benchmark/events.jsonl").read_text().splitlines()
    ]
    if (
        len(sessions) != len(records)
        or {s["id"] for s in sessions} != set(records)
        or len(windows) != 2112
        or len(events) != 2611
    ):
        raise ValueError("Incomplete benchmark")
    return {"sessions": len(records), "windows": len(windows), "events": len(events)}


def unpack(archive, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tf:
        for m in tf:
            target = (dest / m.name).resolve()
            if not target.is_relative_to(dest.resolve()) or m.issym() or m.islnk():
                raise ValueError("Unsafe archive member")
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not m.isfile():
                raise ValueError("Unexpected archive member")
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)


def bootstrap(run):
    run = Path(run).resolve()
    cfg = read(run / "config.json")
    runtime = run / "runtime"
    runtime.mkdir(exist_ok=True)
    from fetch_dependencies import verify as verify_dependencies

    verify_dependencies("motion")
    benchmark = Path(cfg["benchmark"])
    verify(benchmark)
    features = sorted((benchmark / "references").glob("features-*.tar"))
    if not features:
        raise FileNotFoundError(f"No reference feature archives in {benchmark}/references")
    for file in features:
        if not (runtime / (file.name + ".done")).exists():
            unpack(file, runtime)
            (runtime / (file.name + ".done")).write_text("complete")
    if not (runtime / "robot/assets/unitree_g1/g1_mocap_29dof.xml").is_file():
        unpack(ROOT / "assets/robot.tar.gz", runtime / "robot")
    sessions = [
        json.loads(x)
        for x in (benchmark / "motion/benchmark/sessions.jsonl").read_text().splitlines()
    ]
    for s in sessions:
        for t in s["turns"]:
            path = runtime / t["native_feature_path"]
            if not path.is_file():
                raise FileNotFoundError(path)
            t["native_feature_path"] = str(path)
        s["reference_features"] = str(run / "hfd/sessions" / s["id"] / "features.npz")
    ids = cfg.get("session_ids")
    if ids:
        sessions = [s for s in sessions if s["id"] in ids]
    (runtime / "inputs").mkdir(exist_ok=True)
    (runtime / "inputs/gt_inputs.jsonl").write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in sessions)
    )
    plan = read(ROOT / "qwen.lock.json")
    write(runtime / "qwen/model-plan-0.json", plan)
    write(
        runtime / "qwen/model-sources.json",
        {
            "Qwen3.5-4B": dict(
                path=cfg["qwen_path"], revision=plan["revision"], source="pinned_public_weights"
            )
        },
    )
    write(
        runtime / "qwen/gpu-access.json", dict(allowed=True, reason="user-selected evaluation GPUs")
    )
    return cfg


def init(run, model, qwen_path, qwen_python, benchmark):
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        format="hfd-interaction-portable-v1",
        benchmark=str(benchmark.expanduser().resolve()),
        work=str(run),
        predictions=str(run / "predictions"),
        archives=str(run / "archives"),
        model_name=model,
        qwen_path=str(Path(qwen_path).resolve()),
        qwen_python=os.path.abspath(os.path.expanduser(qwen_python)),
        package=str(ROOT),
    )
    if (run / "config.json").exists():
        if read(run / "config.json") != cfg:
            raise ValueError("Existing run configuration differs")
    else:
        write(run / "config.json", cfg)
    bootstrap(run)
    return cfg


def hfd_to_qpos(poses):
    import numpy as np
    from joints import HFD_JOINT_NAMES, NATIVE_JOINT_NAMES

    x = np.asarray(poses)
    idx = [HFD_JOINT_NAMES.index(n) for n in NATIVE_JOINT_NAMES]
    if x.ndim != 2 or x.shape[1] != 36:
        raise ValueError("HFD absolute poses must be [T,36]")
    q = np.concatenate([x[:, 29:36], x[:, :29][:, idx]], axis=1).astype(np.float64)
    norm = np.linalg.norm(q[:, 3:7], axis=1)
    if np.any(norm < 1e-8):
        raise ValueError("Zero quaternion")
    q[:, 3:7] /= norm[:, None]
    return q


def save_prediction(run, sid, qpos, fps, source):
    import numpy as np
    from hfd_bench.motion_io import validate_qpos
    from joints import NATIVE_JOINT_NAMES

    run = Path(run).resolve()
    cfg = read(run / "config.json")
    info = session_index(cfg["benchmark"])[sid]
    q = validate_qpos(qpos)
    fps = float(fps)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid fps")
    duration = info["motion_frames_50hz"] / 50
    if len(q) != math.ceil(duration * fps - 1e-8):
        raise ValueError(
            f"{sid}: expected exactly {math.ceil(duration * fps - 1e-8)} complete timeline frames at {fps} fps, got {len(q)}"
        )
    dest = Path(cfg["predictions"]) / "sessions" / sid
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "prediction_qpos.npz"
    if (dest / "complete.json").exists():
        prior = read(dest / "complete.json")
        if sha(target) != prior["prediction_sha256"]:
            raise ValueError("Existing prediction changed")
        with np.load(target, allow_pickle=False) as z:
            if float(z["fps"]) != fps or not np.array_equal(z["qpos_36"], q):
                raise ValueError("Resume input differs; choose another run")
        return
    temp = target.with_name("prediction_qpos.partial.npz")
    np.savez_compressed(
        temp,
        qpos_36=q,
        fps=np.float64(fps),
        layout=np.asarray("xyz_wxyz_native29"),
        joint_names=np.asarray(NATIVE_JOINT_NAMES),
    )
    temp.replace(target)
    write(
        dest / "complete.json",
        dict(
            case_id=sid,
            full_stream=True,
            human=False,
            prediction_sha256=sha(target),
            frames=len(q),
            fps=fps,
            source=source,
            input_sha256=info["input_sha256"],
        ),
    )


def import_predictions(run, source, fmt, fps):
    import numpy as np
    from joints import NATIVE_JOINT_NAMES

    source = Path(source)
    for sid in session_index(read(Path(run) / "config.json")["benchmark"]):
        if fmt == "hfd-abs-npy":
            f = source / (sid + ".npy")
            q = hfd_to_qpos(np.load(f, allow_pickle=False))
            rate = fps
        else:
            f = source / (sid + ".npz")
            if not f.exists():
                f = source / "sessions" / sid / "prediction_qpos.npz"
            with np.load(f, allow_pickle=False) as z:
                if str(z["layout"]) != "xyz_wxyz_native29":
                    raise ValueError("Explicit native qpos layout required")
                if "joint_names" in z and z["joint_names"].tolist() != list(NATIVE_JOINT_NAMES):
                    raise ValueError("Joint order mismatch")
                q = z["qpos_36"]
                rate = float(z["fps"])
        save_prediction(run, sid, q, rate, dict(path=str(f.resolve()), sha256=sha(f)))
    print("Imported 1024 full streams", flush=True)


def run_stage(run, script, args=(), gpu="0", extra=None):
    cfg = read(Path(run) / "config.json")
    env = dict(
        os.environ,
        HFD_PORTABLE_CONFIG=str(Path(run).resolve() / "config.json"),
        HFD_GPU_ID=gpu,
        CUDA_VISIBLE_DEVICES=gpu,
        HFD_RESIDENT_QWEN="1",
        HFD_QWEN_PYTHON=cfg["qwen_python"],
        HFD_BATCH_ARCHIVE=cfg["archives"],
    )
    if extra:
        env.update(extra)
    return subprocess.run(
        [sys.executable, "-u", str(ROOT / "engine" / script), *args], env=env, check=True
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="command", required=True)
    sp.add_parser("verify").add_argument("--benchmark", type=Path, default=Path("data/bench"))
    p = sp.add_parser("init")
    p.add_argument("--benchmark", type=Path, default=Path("data/bench"))
    p.add_argument("--run", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--qwen-path", required=True)
    p.add_argument("--qwen-python", required=True)
    p = sp.add_parser("import")
    p.add_argument("--run", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--format", choices=["native-qpos-npz", "hfd-abs-npy"], required=True)
    p.add_argument("--fps", type=float, default=50)
    p = sp.add_parser("evaluate")
    p.add_argument("--run", required=True)
    p.add_argument("--gpus", default="0")
    p.add_argument("--session-workers", type=int, default=3)
    p = sp.add_parser("recover")
    p.add_argument("--run", required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--mode", choices=["offline", "final"], required=True)
    p = sp.add_parser("report")
    p.add_argument("--run", required=True)
    p = sp.add_parser("boundaries")
    p.add_argument("--run", required=True)
    a = ap.parse_args()
    if a.command == "verify":
        print(json.dumps(verify(a.benchmark)))
        return
    if a.command == "init":
        init(a.run, a.model, a.qwen_path, a.qwen_python, a.benchmark)
        return
    if a.command == "import":
        import_predictions(a.run, a.source, a.format, a.fps)
        return
    if a.command == "evaluate":
        bootstrap(a.run)
        run_stage(
            a.run, "supervisor.py", ["--gpus", a.gpus, "--session-workers", str(a.session_workers)]
        )
        return
    if a.command == "recover":
        run_stage(a.run, "recover_unknown.py", ["--models", "hfd", "--mode", a.mode], a.gpu)
        return
    if a.command == "report":
        run_stage(a.run, "export_paper.py")
        return
    if a.command == "boundaries":
        run_stage(a.run, "export_boundaries.py")
        return


if __name__ == "__main__":
    main()
