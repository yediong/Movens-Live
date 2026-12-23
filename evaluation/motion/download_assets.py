"""Download the pinned local vision-language model for motion recognition."""

from pathlib import Path
import argparse
from interaction import ROOT, read, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument("asset", choices=["qwen"])
    p.add_argument("--output", required=True)
    a = p.parse_args()
    from huggingface_hub import hf_hub_download

    target = Path(a.output).resolve()
    target.mkdir(parents=True, exist_ok=True)
    if a.asset == "qwen":
        lock = read(ROOT / "qwen.lock.json")
        for rec in lock["files"]:
            f = Path(
                hf_hub_download(
                    lock["repo"],
                    rec["name"],
                    revision=lock["revision"],
                    local_dir=target,
                    token=False,
                )
            )
            if f.stat().st_size != rec["size"]:
                raise ValueError("Qwen file size mismatch: " + rec["name"])
            if rec.get("sha256") and sha(f) != rec["sha256"]:
                raise ValueError("Qwen checksum mismatch: " + rec["name"])
            print("VERIFIED", rec["name"], flush=True)
    print("DOWNLOAD_COMPLETE", a.asset, target)


if __name__ == "__main__":
    main()
