#!/usr/bin/env python3
"""Download the public model assets used by the motion quality scorer."""

from pathlib import Path
import argparse
import os
from quality import ROOT, read, sha, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, help="Asset directory on a disk with >=15 GB free")
    p.add_argument("--config", required=True, help="Write an asset-path JSON for quality/score.py")
    args = p.parse_args()
    from huggingface_hub import hf_hub_download

    root = Path(args.output).expanduser().resolve()
    lock = read(ROOT / "assets.lock.json")
    config = {}
    for key, asset in lock.items():
        folder = root / key
        files = asset.get("files") or {asset["filename"]: asset["sha256"]}
        for filename, expected in files.items():
            target = folder / filename
            if not target.is_file() or sha(target) != expected:
                target = Path(
                    hf_hub_download(
                        repo_id=asset["repo_id"],
                        revision=asset["revision"],
                        filename=filename,
                        local_dir=folder,
                        token=False,
                        endpoint=os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
                    )
                )
            if sha(target) != expected:
                raise ValueError("Downloaded asset hash differs: " + str(target))
        config[key] = str(folder if "files" in asset else folder / asset["filename"])
    write(Path(args.config).expanduser().resolve(), config)
    print("All pinned assets verified. Configuration:", args.config)


if __name__ == "__main__":
    main()
