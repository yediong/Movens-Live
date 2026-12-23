"""Unpack the supplied benchmark inputs, optionally restricting to selected sessions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import tarfile


def extract(root, name, selected):
    with tarfile.open(root / name, "r:") as archive:
        for member in archive:
            path = Path(member.name)
            if not (
                len(path.parts) == 2
                and path.parts[0] == "motion"
                and path.stem in selected
                or len(path.parts) == 3
                and path.parts[0] == "speech"
                and path.parts[1] in selected
            ):
                continue
            target = (root / path).resolve()
            if not member.isfile() or not target.is_relative_to(root):
                raise ValueError(member.name)
            if target.exists():
                if target.stat().st_size != member.size:
                    raise FileExistsError(str(target))
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".partial")
            with archive.extractfile(member) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            tmp.replace(target)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--case", action="append", help="Repeat this option to select multiple case IDs"
    )
    ap.add_argument("--benchmark", type=Path, default=Path("data/bench"))
    args = ap.parse_args()
    root = args.benchmark.expanduser().resolve()
    if not (root / "index/test.jsonl").is_file():
        ap.error(f"Missing {root}/index/test.jsonl. Supply the local benchmark with --benchmark.")
    index = {}
    with (root / "index/test.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            index[row["case_id"]] = row
    selected = set(args.case or index)
    if not selected <= index.keys():
        ap.error("Unknown case ID")
    packs = defaultdict(set)
    for sid in selected:
        for field in ("archive", "video_archive"):
            packs[index[sid][field]].add(sid)
    for name, members in sorted(packs.items()):
        extract(root, name, members)
    for sid in selected:
        row = index[sid]
        for key in ("motion_input", "speech_input", "video"):
            if not (root / row[key]).is_file():
                raise FileNotFoundError(row[key])
        adapter = json.loads((root / row["speech_input"]).read_text())
        if adapter["sample_id"] != sid:
            raise ValueError(sid)
        for event in adapter["model_input"]["inputs"]:
            if not (root / event["audio_path"]).is_file():
                raise FileNotFoundError(event["audio_path"])
    print(f"{len(selected)} sessions ready with motion, audio and video.")


if __name__ == "__main__":
    main()
