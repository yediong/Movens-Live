import argparse
import shutil
from functools import partial
from pathlib import Path

from tqdm import tqdm

from movens_live.config.io import load_config
from movens_live.data.duplex import SIZES, Release
from movens_live.data.prepare import prepare_session, save_split

REVISION = "main"


def sessions(release, root, split, limit, transform, processor):
    from movens_live.data.replay.reader import SessionReplay, cameras

    replay = SessionReplay(root, split)

    def convert(row):
        source = replay.load(row)
        return prepare_session(row, source, cameras(root, row, source), transform, processor)

    for row in release.records(split, limit):
        yield row, partial(convert, row)


def main():
    parser = argparse.ArgumentParser(
        description="Build Movens-Live training and validation sessions."
    )
    parser.add_argument("--config", default="configs/train.json", type=Path)
    parser.add_argument("--backbone", type=Path, default=Path("checkpoints/Qwen2.5-Omni-3B"))
    parser.add_argument("--work", type=Path, default=Path("data/duplex/work"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    parser.add_argument(
        "--archive-root", type=Path, help="Read all files from a local Movens-Duplex snapshot"
    )
    size = parser.add_mutually_exclusive_group(required=True)
    size.add_argument(
        "--limit", type=int, help="First N sessions per split. N=1 needs only the starter archive."
    )
    size.add_argument(
        "--all", action="store_true", help="Prepare all training and validation sessions"
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not all(shutil.which(program) for program in ("ffmpeg", "ffprobe")):
        parser.error("Install FFmpeg with ffprobe before preparing sessions")
    root = args.work.resolve()
    release = Release(
        args.archive_root, revision=REVISION, local_only=args.archive_root is not None
    )
    if args.limit != 1:
        release.archives()
    config = load_config(args.config)
    from transformers import Qwen2_5OmniProcessor

    processor = Qwen2_5OmniProcessor.from_pretrained(str(args.backbone), local_files_only=True)
    release.starter(root)
    if args.limit != 1:
        release.restore(root, "source_assets.jsonl.gz")
        release.restore(root, "media.jsonl.gz")
    seen = set()
    for split, total in SIZES.items():
        stream = sessions(release, root, split, args.limit, config.data.transform, processor)
        ids = save_split(
            args.output, split, tqdm(stream, desc=split, total=min(total, args.limit or total))
        )
        if seen.intersection(ids):
            raise ValueError("Train and validation share session IDs")
        seen.update(ids)


if __name__ == "__main__":
    main()
