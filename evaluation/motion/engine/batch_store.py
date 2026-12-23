"""32-session immutable archives; verified commit precedes scratch cleanup."""

from pathlib import Path
import os
import json
import hashlib
import tarfile
import shutil
import time

SIZE = 32
SUMMARY = ("rules.json", "hybrid.json", "forced.json")


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def atomic(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".partial")
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2))
    os.replace(tmp, p)


class Store:
    def __init__(self, work, dest):
        self.work = Path(work)
        self.dest = Path(dest)
        self.dest.mkdir(parents=True, exist_ok=True)
        self.done = set()
        for idx in self.dest.glob("*/batch-*.json"):
            v = json.loads(idx.read_text())
            tar = idx.with_suffix(".tar")
            if not tar.is_file() or tar.stat().st_size != v["archive_bytes"]:
                raise ValueError(f"Archive missing/truncated: {tar}")
            needed = []
            for sid in v["sessions"]:
                for name in SUMMARY:
                    p = self.work / v["model"] / "sessions" / sid / name
                    if not p.exists():
                        needed.append(p.relative_to(self.work).as_posix())
            if needed:
                if sha(tar) != v["archive_sha256"]:
                    raise ValueError("Archive checksum mismatch")
                with tarfile.open(tar) as tf:
                    for name in needed:
                        data = tf.extractfile(name).read()
                        p = self.work / name
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(data)
            self.done.update((v["model"], sid) for sid in v["sessions"])

    def completed(self, model, sid):
        return (model, sid) in self.done

    def commit(self, model, number, sessions):
        ids = [s["id"] for s in sessions]
        if all(self.completed(model, s) for s in ids):
            return
        if os.statvfs(self.dest).f_favail < 128:
            raise RuntimeError("Shared inode reserve reached; scratch preserved")
        if shutil.disk_usage(self.work).free < 2 * 1024**3:
            raise RuntimeError("Local disk reserve reached; scratch preserved")
        dest = self.dest / model
        dest.mkdir(exist_ok=True)
        target = dest / f"batch-{number:03d}.tar"
        index = target.with_suffix(".json")
        tmp = self.work / f"{model}-batch-{number:03d}.tar"
        roots = []
        for sid in ids:
            for name in SUMMARY:
                if not (self.work / model / "sessions" / sid / name).is_file():
                    raise ValueError(f"Incomplete session {model}/{sid}/{name}")
            roots.extend([self.work / model / "sessions" / sid, self.work / model / "videos" / sid])
            roots.extend(sorted((self.work / model / "cache").glob(sid + "__*.npz")))
        checks = {}
        with tarfile.open(tmp, "w", dereference=False) as tf:
            for p in roots:
                if not p.exists():
                    continue
                tf.add(p, arcname=p.relative_to(self.work).as_posix())
                files = p.rglob("*") if p.is_dir() else [p]
                for f in files:
                    if f.is_file() and not f.is_symlink():
                        checks[f.relative_to(self.work).as_posix()] = sha(f)

        with tarfile.open(tmp) as tf:
            for name, digest in checks.items():
                if hashlib.sha256(tf.extractfile(name).read()).hexdigest() != digest:
                    raise ValueError("Archive member mismatch: " + name)
        digest = sha(tmp)
        upload = target.with_suffix(".tar.partial")
        shutil.copyfile(tmp, upload)
        if sha(upload) != digest:
            raise ValueError("Uploaded archive checksum mismatch")
        os.replace(upload, target)
        errors = []
        for sid in ids:
            v = json.loads((self.work / model / "sessions" / sid / "forced.json").read_text())
            if v["technical_unknown"]:
                errors.append(dict(session=sid, technical_unknown=v["technical_unknown"]))
        atomic(
            index,
            dict(
                version=1,
                model=model,
                batch=number,
                sessions=ids,
                archive_bytes=target.stat().st_size,
                archive_sha256=digest,
                members_sha256=checks,
                technical_failures=errors,
                committed=time.time(),
            ),
        )
        self.done.update((model, sid) for sid in ids)

        for p in roots:
            if not p.exists():
                continue
            if p.is_dir() and p.parent.name == "sessions":
                for child in p.iterdir():
                    if child.name in SUMMARY:
                        continue
                    if child.is_dir() and not child.is_symlink():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
            elif p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
        tmp.unlink()
        print("ARCHIVED", model, number, len(ids), len(checks), target.stat().st_size, flush=True)

    def publish_scores(self, model):
        source = self.work / model / "scores"
        dest = self.dest / model
        if source.exists():
            tmp = self.work / f"{model}-scores.tar"
            with tarfile.open(tmp, "w") as tf:
                tf.add(source, arcname="scores")
            upload = dest / "scores.tar.partial"
            shutil.copyfile(tmp, upload)
            if sha(upload) != sha(tmp):
                raise ValueError("Score archive mismatch")
            os.replace(upload, dest / "scores.tar")
            tmp.unlink()
        if (self.work / model / "summary.json").exists():
            atomic(
                dest / "summary.json", json.loads((self.work / model / "summary.json").read_text())
            )
