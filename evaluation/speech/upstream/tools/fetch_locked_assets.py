"""Download the speech evaluation models and dependencies."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import ssl
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co")


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_archive(row):
    path = ROOT / row["archive"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or checksum(path) != row["sha256"]:
        part = path.with_suffix(path.suffix + ".partial")
        ca = Path("/etc/ssl/certs/ca-bundle.crt")
        context = ssl.create_default_context(cafile=str(ca) if ca.exists() else None)
        request = urllib.request.Request(row["url"], headers={"User-Agent": "HFD-Bench/0.1.0"})
        with (
            urllib.request.urlopen(request, context=context, timeout=120) as inp,
            part.open("wb") as out,
        ):
            shutil.copyfileobj(inp, out, 1024 * 1024)
        if checksum(part) != row["sha256"]:
            raise ValueError("Archive hash mismatch: " + row["archive"])
        part.replace(path)
    dest = (ROOT / row["extract_to"]).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path) as archive:
        for member in archive:
            target = (dest / member.name).resolve()
            if not target.is_relative_to(dest) or not (member.isdir() or member.isfile()):
                raise ValueError("Unsafe archive entry: " + member.name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as inp, target.open("wb") as out:
                shutil.copyfileobj(inp, out)
    print("READY", row["name"], flush=True)


def fetch_model(row):
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    from huggingface_hub import snapshot_download

    dest = ROOT / row["local_dir"]
    snapshot_download(
        row["repository"],
        revision=row["revision"],
        local_dir=dest,
        endpoint=ENDPOINT,
        token=False,
        allow_patterns=row["patterns"],
        max_workers=4,
    )
    for relative, expected in row.get("files", {}).items():
        if checksum(dest / relative) != expected:
            raise ValueError("Weight/artifact hash mismatch: " + relative)
    if row["name"] == "judge":
        lock = json.loads((ROOT / "docs/release/model_locks/qwen3-4b.json").read_text())
        for name, expected in lock["files"].items():
            if checksum(dest / name) != expected:
                raise ValueError("Pinned judge file changed: " + name)
        lock.update(path=str(dest), endpoint=ENDPOINT)
        (dest / "hfd_model_lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    print("READY", row["name"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=["asr", "judge", "speech-quality", "all"], default="all")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    lock = json.loads((ROOT / "docs/release/asset_lock.json").read_text())
    if a.list:
        print(json.dumps(lock, indent=2))
        return
    for row in lock["archives"]:
        if a.group == "all" or a.group in row["groups"]:
            fetch_archive(row)
    for row in lock["models"]:
        if a.group == "all" or a.group in row["groups"]:
            fetch_model(row)


if __name__ == "__main__":
    main()
