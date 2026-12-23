"""Install the public evaluator dependencies pinned by the two motion tracks."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
import time
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(item):
    path, url, expected = item
    if path.is_file() and digest(path) == expected:
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(4):
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            target = Path(tmp) / "part"
            try:
                with urlopen(url, timeout=90) as response, target.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                if digest(target) != expected:
                    raise ValueError(f"Unexpected content for {path.name}")
                os.replace(target, path)
                return
            except (URLError, TimeoutError, ConnectionError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)


def verify(track):
    dest = ROOT / track
    spec = json.loads((dest / "dependencies.json").read_text())
    for name, expected in spec["files"].items():
        path = dest / name
        if (
            not path.is_file()
            or path.is_symlink()
            or not path.resolve().is_relative_to(dest)
            or digest(path) != expected
        ):
            raise ValueError(
                f"Missing or modified {name}. Run python evaluation/fetch_dependencies.py {track}."
            )


def fetch(track):
    dest = ROOT / track
    spec = json.loads((dest / "dependencies.json").read_text())
    url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{spec['folder']}"
    jobs = []
    for name, expected in spec["files"].items():
        path = dest / name
        if not path.resolve().is_relative_to(dest) or path.is_symlink():
            raise ValueError(f"Path outside the evaluator directory: {name}")
        jobs.append((path, f"{url}/{quote(name)}", expected))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, jobs))
    print(f"{track}: verified {len(jobs)} dependencies")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", choices=["motion", "quality", "all"])
    args = parser.parse_args()
    for track in ("motion", "quality") if args.track == "all" else (args.track,):
        fetch(track)
