#!/usr/bin/env python3
"""Portable fixed-window scoring of complete causal HFD/G1 motion streams."""

from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
PROTOCOL = "full_stream_fixed_gt_windows_v1"
LAYOUT = "xyz_wxyz_native29"


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def verify_files(benchmark):
    for name in ("reference_qpos.npz", "windows.jsonl"):
        path = Path(benchmark) / "quality" / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Supply a local Movens-Duplex Bench directory."
            )


def extract_checked(archive, destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as stream:
        for item in stream:
            target = (destination / item.name).resolve()
            if not target.is_relative_to(destination) or not (item.isfile() or item.isdir()):
                raise ValueError("Unsafe archive entry: " + item.name)
            if item.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            data = stream.extractfile(item)
            if target.exists():
                digest = hashlib.sha256()
                for chunk in iter(lambda: data.read(8 * 1024**2), b""):
                    digest.update(chunk)
                if sha(target) != digest.hexdigest():
                    raise ValueError("Existing extracted file differs: " + str(target))
                continue
            tmp = target.with_suffix(target.suffix + ".partial")
            with tmp.open("wb") as out:
                shutil.copyfileobj(data, out, 8 * 1024**2)
            tmp.replace(target)


def bootstrap():
    from fetch_dependencies import verify

    verify("quality")
    extract_checked(ROOT / "vendor/OmniHM_bench_code_20260927.tar.gz", ROOT / "vendor/OmniHM_bench")
    extract_checked(ROOT / "vendor/OMG_code_20260927.tar.gz", ROOT / "vendor/OMG")

    runtime = ROOT / ".runtime"
    runtime.mkdir(exist_ok=True)
    gitdir = runtime / "official-omg.git"
    omg = ROOT / "vendor/OMG/OMG"
    env = dict(os.environ)
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(name, None)
    if not gitdir.exists():
        subprocess.run(
            ["git", "init", "--bare", str(gitdir)], check=True, env=env, stdout=subprocess.DEVNULL
        )
    env.update(GIT_DIR=str(gitdir), GIT_WORK_TREE=str(omg))
    head = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"], env=env, capture_output=True, text=True
    )
    if head.returncode:
        subprocess.run(["git", "add", "--all"], cwd=omg, env=env, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=HFD archive snapshot",
                "-c",
                "user.email=archive@localhost",
                "commit",
                "-m",
                "Verified official archive snapshot; not upstream history",
            ],
            cwd=omg,
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], env=env, text=True).strip()
    write(
        runtime / "official_archive_provenance.json",
        dict(
            kind="local_archive_snapshot_not_upstream_commit",
            commit=commit,
            archive_sha256=sha(ROOT / "vendor/OMG_code_20260927.tar.gz"),
        ),
    )
    bridge()
    print("Verified official archives extracted; no model or dataset downloads performed.")


def bridge(assets=None):
    from hfd_bench.metrics.motion_quality import OmniHM

    config = dict(
        vendor_dir="vendor/OmniHM_bench/OmniHM_bench",
        omg_dir=str(ROOT / "vendor/OMG/OMG"),
        execution="official_batched_fk",
        fk_chunk_size=16,
        robot_xml=str(ROOT / "vendor/OMG/OMG/assets/holomotion/g1_29dof/scene_29dof.xml"),
    )
    if assets:
        config.update(assets)
    return OmniHM(config, bench_root=ROOT)


def check_assets(path):
    config = read(path)
    pinned = read(ROOT / "assets.lock.json")
    for key in ("evaluator_checkpoint", "tracking_onnx"):
        if sha(config[key]) != pinned[key]["sha256"]:
            raise ValueError("Wrong model asset: " + key)
    for name, expected in pinned["t5_path"]["files"].items():
        if sha(Path(config["t5_path"]) / name) != expected:
            raise ValueError("T5 file differs: " + name)
    resolved = {
        k: str(Path(config[k]).expanduser().resolve())
        for k in ("evaluator_checkpoint", "tracking_onnx", "t5_path")
    }

    canonical = (
        ROOT
        / "vendor/OMG/OMG/models/HoloMotion/HoloMotion_v1.2/holomotion_v1.2_motion_tracking_model/exported/model.onnx"
    )
    if canonical.exists():
        if (
            canonical.resolve() != Path(resolved["tracking_onnx"])
            and sha(canonical) != pinned["tracking_onnx"]["sha256"]
        ):
            raise ValueError("Existing canonical HoloMotion asset differs")
    else:
        if canonical.is_symlink():
            canonical.unlink()
        canonical.parent.mkdir(parents=True, exist_ok=True)
        canonical.symlink_to(resolved["tracking_onnx"])
    return resolved


def setup_official_runtime():
    provenance = read(ROOT / ".runtime/official_archive_provenance.json")
    if provenance["kind"] != "local_archive_snapshot_not_upstream_commit":
        raise ValueError("Unexpected official source provenance")
    os.environ.update(
        GIT_DIR=str(ROOT / ".runtime/official-omg.git"),
        GIT_WORK_TREE=str(ROOT / "vendor/OMG/OMG"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
    )
    os.environ.pop("OMG_LOCAL_SRC", None)
    os.environ.pop("GIT_INDEX_FILE", None)
    return provenance


if __name__ == "__main__":
    bootstrap()
