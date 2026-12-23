"""Stable serialization and content hashes; no writes into source directories."""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import time
import uuid


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def provenance(config, **extra):
    root = Path(__file__).resolve().parents[2]

    def git(*args):
        p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return p.stdout.strip() if not p.returncode else None

    return dict(
        framework_version="0.1.0",
        created_at=time.time(),
        source_commit=git("rev-parse", "HEAD"),
        source_dirty=bool(git("status", "--porcelain", "--", "HFD_bench")),
        config=config,
        config_sha256=digest(config),
        **extra,
    )


def safe_output(path, sources):
    p = Path(path).resolve()
    for source in sources:
        s = Path(source).resolve()
        if p == s or p.is_relative_to(s):
            raise ValueError(
                "Evaluation output must not be inside read-only source data: " + str(p)
            )
    return p
