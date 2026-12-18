from contextlib import contextmanager
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from movens_live.checkpoint_lease import inference_checkpoint_lease, remove_checkpoint_unless_in_use

READY = "checkpoint_complete.json"
RECEIPT = "checkpoint_mirror_receipt.json"
METADATA = (
    "run_config.json",
    "argv.txt",
    "dataset_statistics.json",
    "architecture_manifest.json",
    "architecture_parameters.json",
    "control_token_contract.json",
    "control_tokenizer",
)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp-" + str(os.getpid()))
    try:
        with tmp.open("w") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


@contextmanager
def publication_lock(checkpoints, *, exclusive=False):
    checkpoints = Path(checkpoints)
    checkpoints.mkdir(parents=True, exist_ok=True)
    with (checkpoints / ".publish.lock").open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield


def publish_directory(staging, destination):
    staging, destination = (Path(staging), Path(destination))
    with publication_lock(destination.parent, exclusive=True):
        retired = destination.with_name("." + destination.name + ".retired")
        if retired.exists() and (not destination.exists()):
            os.replace(retired, destination)
        elif retired.exists():
            shutil.rmtree(retired)
        if destination.exists():
            os.replace(destination, retired)
        try:
            os.replace(staging, destination)
        except BaseException:
            if retired.exists() and (not destination.exists()):
                os.replace(retired, destination)
            raise
        if retired.exists():
            shutil.rmtree(retired)


def mark_complete(checkpoint, step):
    atomic_json(Path(checkpoint) / READY, {"step": int(step), "version": uuid.uuid4().hex})


def desired_checkpoints(run):
    parent = Path(run) / "checkpoints"
    if not parent.exists():
        return []
    regular = sorted(
        (
            p
            for p in parent.iterdir()
            if re.fullmatch("ckpt_\\d+", p.name) and (p / READY).is_file()
        ),
        key=lambda p: int(p.name[5:]),
    )[-2:]
    best = parent / "best_ckpt"
    return regular + ([best] if (best / READY).is_file() else [])


def prune_checkpoints(parent, keep=2):
    parent = Path(parent)
    regular = sorted(
        (p for p in parent.iterdir() if re.fullmatch("ckpt_\\d+", p.name) and p.is_dir()),
        key=lambda p: int(p.name[5:]),
    )
    for path in regular[: -max(1, int(keep))]:
        remove_checkpoint_unless_in_use(path)


def _version(path):
    try:
        return json.loads((Path(path) / READY).read_text())["version"]
    except (OSError, ValueError, KeyError):
        return None


def _matches(destination, version):
    try:
        receipt = json.loads((destination / RECEIPT).read_text())
        return receipt["version"] == version and all(
            (
                (destination / name).stat().st_size == info["size"]
                for name, info in receipt["files"].items()
            )
        )
    except (OSError, ValueError, KeyError):
        return False


@contextmanager
def pinned_snapshot(checkpoint):
    checkpoint = Path(checkpoint)
    snapshots = checkpoint.parent.parent / ".checkpoint_sync"
    snapshots.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="snapshot-", dir=snapshots) as name:
        snapshot = Path(name)
        with publication_lock(checkpoint.parent):
            if checkpoint.name == "best_ckpt":
                shutil.copytree(checkpoint, snapshot, copy_function=os.link, dirs_exist_ok=True)
            else:
                with inference_checkpoint_lease(checkpoint):
                    shutil.copytree(checkpoint, snapshot, copy_function=os.link, dirs_exist_ok=True)
        yield snapshot


class Mirror:
    def __init__(self, source, destination, status, bytes_per_second=64 * 1024**2):
        self.source, self.destination, self.status = (Path(source), Path(destination), Path(status))
        self.limit = max(float(bytes_per_second), 0)

    def report(self, state, **fields):
        atomic_json(
            self.status,
            dict(
                state=state,
                source=str(self.source),
                destination=str(self.destination),
                updated_at=time.time(),
                **fields,
            ),
        )

    def _copy_file(self, source, destination, progress):
        digest = hashlib.sha256()
        with source.open("rb") as incoming, destination.open("wb") as outgoing:
            while True:
                block = incoming.read(4 * 1024**2)
                if not block:
                    break
                outgoing.write(block)
                digest.update(block)
                progress["completed_bytes"] += len(block)
                elapsed = time.monotonic() - progress["began"]
                if self.limit:
                    time.sleep(max(0, progress["completed_bytes"] / self.limit - elapsed))
                if time.monotonic() - progress["reported"] >= 1:
                    self.report(
                        "copying",
                        checkpoint=progress["checkpoint"],
                        phase_label="Syncing " + progress["checkpoint"],
                        completed_bytes=progress["completed_bytes"],
                        total_bytes=progress["total_bytes"],
                        speed_bps=progress["completed_bytes"] / max(elapsed, 0.001),
                    )
                    progress["reported"] = time.monotonic()
            outgoing.flush()
            os.fsync(outgoing.fileno())
        return {"size": source.stat().st_size, "sha256": digest.hexdigest()}

    def sync_one(self, checkpoint):
        destination = self.destination / "checkpoints" / checkpoint.name
        if _matches(destination, _version(checkpoint)):
            return False
        with pinned_snapshot(checkpoint) as snapshot:
            version = _version(snapshot)
            if _matches(destination, version):
                return False
            destination.parent.mkdir(parents=True, exist_ok=True)
            staging = destination.with_name("." + destination.name + ".partial")
            if staging.exists():
                shutil.rmtree(staging)
            staging.mkdir()
            files = [p for p in snapshot.rglob("*") if p.is_file() and p.name != RECEIPT]
            total = sum((p.stat().st_size for p in files))
            progress = dict(
                began=time.monotonic(),
                reported=0,
                checkpoint=checkpoint.name,
                total_bytes=total,
                completed_bytes=0,
            )
            receipt = {}
            self.destination.mkdir(parents=True, exist_ok=True)
            for name in METADATA:
                path = self.source / name
                if path.is_dir():
                    for file in path.rglob("*"):
                        if file.is_file():
                            target = self.destination / file.relative_to(self.source)
                            target.parent.mkdir(parents=True, exist_ok=True)
                            tmp = target.with_name("." + target.name + ".tmp")
                            shutil.copyfile(file, tmp)
                            os.replace(tmp, target)
                elif path.is_file():
                    tmp = self.destination / ("." + name + ".tmp")
                    shutil.copyfile(path, tmp)
                    os.replace(tmp, self.destination / name)
            try:
                for path in files:
                    rel = path.relative_to(snapshot)
                    target = staging / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    receipt[str(rel)] = self._copy_file(path, target, progress)
                atomic_json(staging / RECEIPT, {"version": version, "files": receipt})
                publish_directory(staging, destination)
                if checkpoint.name == "best_ckpt":
                    info = destination / "best_eval_metric.json"
                    if info.exists():
                        atomic_json(destination.parent / info.name, json.loads(info.read_text()))
                prune_checkpoints(destination.parent)
                self.report(
                    "complete",
                    checkpoint=checkpoint.name,
                    completed_bytes=total,
                    total_bytes=total,
                    phase_label="Synced " + checkpoint.name,
                    speed_bps=total / max(time.monotonic() - progress["began"], 0.001),
                )
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise
        return True

    def sync_pending(self):
        for checkpoint in desired_checkpoints(self.source):
            try:
                self.sync_one(checkpoint)
            except FileNotFoundError:
                if checkpoint.exists():
                    raise
        parent = self.source / "checkpoints"
        if parent.exists():
            prune_checkpoints(parent)


def _pid_identity(pid):
    try:
        return Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except OSError:
        return None


def start_checkpoint_mirror(run, output_root):
    root = os.environ.get("MOVENS_CHECKPOINT_MIRROR_ROOT", "").strip()
    if not root:
        return
    source, output_root = (Path(run).resolve(), Path(output_root).resolve())
    try:
        destination = Path(root).resolve() / source.relative_to(output_root)
    except ValueError as error:
        raise ValueError("Checkpoint run must be inside train.output_dir") from error
    if source == destination:
        return
    status = os.environ.get("MOVENS_CHECKPOINT_SYNC_STATUS", "data/checkpoint-sync-status.json")
    command = [
        sys.executable,
        "-m",
        "movens_live.checkpoint_mirror",
        str(source),
        str(destination),
        "--status",
        status,
        "--parent",
        str(os.getpid()),
        "--identity",
        _pid_identity(os.getpid()) or "",
        "--limit-mib",
        os.environ.get("MOVENS_CHECKPOINT_SYNC_MIB", "64"),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get("PYTHONPATH", "")
    )
    with (source / "checkpoint-sync.log").open("ab") as log:
        subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            env=env,
            start_new_session=True,
            close_fds=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--parent", type=int)
    parser.add_argument("--identity", default="")
    parser.add_argument("--limit-mib", type=float, default=64)
    args = parser.parse_args()
    os.nice(10)
    args.source.mkdir(parents=True, exist_ok=True)
    with (args.source / ".checkpoint-mirror.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        shutil.rmtree(args.source / ".checkpoint_sync", ignore_errors=True)
        mirror = Mirror(args.source, args.destination, args.status, args.limit_mib * 1024**2)
        while True:
            try:
                mirror.sync_pending()
                pending = [
                    p.name
                    for p in desired_checkpoints(args.source)
                    if not _matches(args.destination / "checkpoints" / p.name, _version(p))
                ]
                if not pending:
                    mirror.report(
                        "complete",
                        phase_label="Latest two and best checkpoints synced",
                        completed_bytes=1,
                        total_bytes=1,
                        checkpoints=[p.name for p in desired_checkpoints(args.source)],
                    )
                if not args.parent or _pid_identity(args.parent) != args.identity:
                    if not pending:
                        break
                time.sleep(2)
            except Exception as error:
                mirror.report(
                    "retrying",
                    phase_label="Sync failed. Retaining local checkpoints and retrying.",
                    error=f"{type(error).__name__}: {error}",
                )
                time.sleep(10)


if __name__ == "__main__":
    main()


def _pointer_paths(env):
    remote = Path(env["MOVENS_CURRENT_TRAINING"])
    local = Path(
        env.get(
            "MOVENS_CURRENT_TRAINING_LOCAL", str(remote.with_name("current-training.local.json"))
        )
    )
    return (local, remote)


def _read_pointer(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def load_current_training(env=None):
    env = os.environ if env is None else env
    valid = []
    for path in _pointer_paths(env):
        state = _read_pointer(path)
        try:
            checkpoint = Path(state["checkpoint"])
            marker = json.loads((checkpoint / READY).read_text())
            boundary = json.loads((checkpoint / "full_duplex_source_boundary.json").read_text())
            if (
                not boundary.get("source_group_complete")
                or boundary["global_step"] != marker["step"]
            ):
                continue
            if any(
                (
                    env.get(key) and state.get(field) != env[key]
                    for key, field in (
                        ("MOVENS_DATA_REVISION", "data_revision"),
                        ("MOVENS_PIPELINE_REVISION", "pipeline_revision"),
                    )
                )
            ):
                continue
            if state.get("checkpoint_step", marker["step"]) != marker["step"]:
                continue
            valid.append((marker["step"], state.get("updated_at", 0), state))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if not valid:
        raise ValueError("No complete checkpoint pointer matches the current dataset")
    return max(valid, key=lambda item: item[:2])[2]


def publish_current_checkpoint(checkpoint, env=None):
    env = os.environ if env is None else env
    if env.get("MOVENS_TRACK_CURRENT_CHECKPOINT") != "1":
        return
    checkpoint = Path(checkpoint)
    marker = json.loads((checkpoint / READY).read_text())
    boundary = json.loads((checkpoint / "full_duplex_source_boundary.json").read_text())
    if not boundary.get("source_group_complete") or boundary["global_step"] != marker["step"]:
        raise ValueError("Current checkpoint must have a complete source cursor")
    local, remote = _pointer_paths(env)
    states = [_read_pointer(p) for p in (local, remote)]
    state = max(states, key=lambda item: (item.get("updated_at", 0), bool(item))).copy()
    state.update(
        previous_checkpoint=state.get("checkpoint"),
        checkpoint=str(checkpoint),
        run=str(checkpoint.parent.parent),
        checkpoint_step=marker["step"],
        data_directory=env.get("MOVENS_FINAL_SESSION_DIRECTORY"),
        pipeline_root=env.get("MOVENS_PIPELINE_ROOT"),
        audio_root=env.get("MOVENS_PUBLISHED_AUDIO_ROOT"),
        data_revision=env.get("MOVENS_DATA_REVISION"),
        pipeline_revision=env.get("MOVENS_PIPELINE_REVISION"),
        code_root=str(Path(__file__).resolve().parents[2]),
        updated_at=time.time(),
        resume_environment={
            k: env[k]
            for k in (
                "MOVENS_SOURCE_ORDER_BATCH_SIZE",
                "MOVENS_RESUME_PREFIX_EPOCH",
                "MOVENS_RESUME_PREFIX_SOURCES",
            )
            if k in env
        },
    )
    failures = []
    for path in dict.fromkeys((local, remote)):
        try:
            atomic_json(path, state)
        except OSError as error:
            failures.append(dict(path=str(path), error=str(error), errno=error.errno))
            print(
                f"[checkpoint-pointer] Update deferred: {path}: {error}; complete checkpoint retained at {checkpoint}",
                flush=True,
            )
    status = dict(
        checkpoint=str(checkpoint),
        step=marker["step"],
        updated_at=time.time(),
        state="deferred" if failures else "complete",
        failures=failures,
    )
    try:
        atomic_json(checkpoint.parent.parent / "checkpoint-pointer-status.json", status)
    except OSError as error:
        print(f"[checkpoint-pointer] Status write deferred: {error}", flush=True)
    return status
