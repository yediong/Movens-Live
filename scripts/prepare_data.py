import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
from collections import defaultdict
from functools import partial
from itertools import islice
from pathlib import Path

from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url
from huggingface_hub.errors import GatedRepoError, LocalTokenNotFoundError
from tqdm import tqdm

from movens_live.config.io import load_config
from movens_live.data.prepare import prepare_session, save_split

DATA = ("Tinghong-Ye66/Movens-Duplex", "217f47229e716a5e02c4738c6a383315decc31a8")
MEDIA = ("Tinghong-Ye22/data_vqa_all_1025", "a6c1b2c23bf82219c7c39b4285fb9cb90d7577b5")
REPLAY = ("Tinghong-Ye22/data_vqa_pipeline_1025", "ea23de1ebf62e547b04d87cec81126e38a45ce8d")
TOTALS = {"train": 258045, "val": 512}
SUPPORT = (
    "releases/hesitation_prefix_20261030/metadata/final_session_delivery/replay_support.tar.gz"
)


def download(repo, name):
    return Path(hf_hub_download(repo[0], name, revision=repo[1], repo_type="dataset", token=False))


def records(split, limit):
    count = 0
    for i in range(8):
        name = f"sessions/{split}-{i:02d}.jsonl.gz"
        with gzip.open(download(DATA, name)) as f:
            for line in f:
                row = json.loads(line)
                if row["split"] != split:
                    raise ValueError(f"Wrong split in {name}")
                yield row
                count += 1
                if count == limit:
                    return
    if count != TOTALS[split]:
        raise ValueError(f"Expected {TOTALS[split]} records in {split}, found {count}")


def unpack(root, repo, name, digest, prefixes):
    marker = root / (Path(name).name + ".ready")
    if marker.is_file() and marker.read_text() == digest:
        return
    path = download(repo, name)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected archive contents in {name}")
    with tarfile.open(path) as archive:
        for member in archive:
            if not member.name.startswith(prefixes) or member.isdir():
                continue
            target = root / member.name
            if not member.isfile() or not target.resolve().is_relative_to(root):
                raise ValueError(f"Unexpected archive member {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    marker.write_text(digest)


def setup(root):
    if sys.version_info < (3, 11):
        raise RuntimeError("The session replay loader requires Python 3.11 or 3.12")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Install FFmpeg before preparing sessions")
    root.mkdir(parents=True, exist_ok=True)
    unpack(
        root,
        REPLAY,
        "code.tar.gz",
        "4bdde938aa75c26c8d34b2729dc698378a10dfac8fab92741771b303854d7dc8",
        ("code/hfd_data/", "code/upstream/code-HFD/src/", "code/configs/production.yaml"),
    )
    unpack(
        root,
        MEDIA,
        "metadata/hfd_store.tar.gz",
        "d3d6749741aa58edaeb569998d8b310f52285c68585cb97dcfaa4f6818fad073",
        ("dataset/source/hfd_store/",),
    )
    unpack(
        root,
        MEDIA,
        SUPPORT,
        "fd7e64fcd673cc65ddeee82e0928d6ddb5dd41ae4945aa8f3caf44bddb94db54",
        ("dataset/annotations/third_party_full_subsets/",),
    )
    (root / "logs").mkdir(exist_ok=True)
    binary = root / "code/bin/ffmpeg"
    binary.parent.mkdir(exist_ok=True)
    if binary.is_symlink() and not binary.is_file():
        binary.unlink()
    if not binary.is_file():
        binary.symlink_to(ffmpeg)
    os.environ["HFD_ROOT"] = str(root)
    os.environ["HFD_DATA_ROOT"] = str(root / "dataset")
    sys.path.insert(0, str(root / "code"))


def check_source_access(root):
    if os.environ.get("HFD_OFFLINE") == "1" or (root / "dataset/sessions/source_assets").is_dir():
        return
    source = json.loads((root / "dataset/source/hfd_store/revision.json").read_text())
    url = hf_hub_url(
        source["repo"], "MANIFEST.json", revision=source["revision"], repo_type="dataset"
    )
    try:
        get_hf_file_metadata(url, token=True, timeout=30)
    except (GatedRepoError, LocalTokenNotFoundError) as exc:
        raise RuntimeError(
            f"Request access to https://huggingface.co/datasets/{source['repo']} "
            "and run `hf auth login` with the approved account."
        ) from exc


def media_files(row):
    if row["has_visual_overlay"]:
        yield row["video"]["video_path"]
        for role in ("inputs", "targets"):
            for event in row["duplex"][role]:
                yield event["audio"]["audio_path"]


def restore_media(root, limit):
    selected = (
        None
        if limit is None
        else {p for split in TOTALS for row in records(split, limit) for p in media_files(row)}
    )
    todo = defaultdict(dict)
    with gzip.open(download(DATA, "media.jsonl.gz")) as f:
        for line in f:
            row = json.loads(line)
            name = row["path"]
            if selected is not None:
                if name not in selected:
                    continue
                selected.remove(name)
            dest = root / name
            if not dest.is_file() or dest.stat().st_size != row["bytes"]:
                todo[row["shard"]][name] = row["bytes"]
    if selected:
        raise ValueError(f"Missing media index entry for {min(selected)}")
    for shard, wanted in tqdm(todo.items(), desc="Media archives"):
        with tarfile.open(download(MEDIA, shard), "r:") as tar:
            for member in tar:
                name = member.name
                if name not in wanted:
                    continue
                dst = root / name
                if (
                    not dst.resolve().is_relative_to(root)
                    or not member.isfile()
                    or member.size != wanted.pop(name)
                ):
                    raise ValueError(f"Invalid media member {name}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                with (
                    tar.extractfile(member) as src,
                    tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as tmp,
                ):
                    shutil.copyfileobj(src, tmp)
                Path(tmp.name).replace(dst)
                if not wanted:
                    break
        if wanted:
            raise ValueError(f"Missing {min(wanted)} in {shard}")


def grouped_assets(root, session):
    from hfd_data.matching.session_assets import materialize

    selection = json.loads((root / session["local_selection_path"]).read_text())
    audio = Path(session["frozen_audio_path"]).relative_to("dataset/sessions/source_assets")
    production = audio.parents[2]
    files = []
    for uid in selection["session_ids"]:
        if not uid.isalnum():
            raise ValueError("Invalid source identifier")
        files.extend(
            str(production / folder / audio.parent.name / (uid + ext))
            for folder, ext in (("audio", ".wav"), ("timelines", ".npz"))
        )
    materialize({"required_source_assets": files}, root)


def sessions(root, replay, split, limit, transform, processor):
    from hfd_data.export.final_loader import FinalSessionDataset, resolve_paths

    restored = set()

    class Batch(FinalSessionDataset):
        def __init__(self, rows):
            self.rows = rows
            self.root = root
            self.replay = replay

        def __len__(self):
            return len(self.rows)

        def record(self, index):
            return resolve_paths(self.rows[index], self.root)

        def convert(self, index):
            session = self.rows[index]["session"]
            if "original_session_id" in session and not session.get("required_source_assets"):
                selection = session["local_selection_path"]
                if selection not in restored:
                    grouped_assets(root, session)
                    restored.add(selection)
            raw = self[index]
            return prepare_session(
                self.rows[index], raw, self.packets(index, source=raw), transform, processor
            )

    rows = records(split, limit)
    while batch := list(islice(rows, 64)):
        ds = Batch(batch)
        for i, row in enumerate(batch):
            yield row, partial(ds.convert, i)


def main():
    parser = argparse.ArgumentParser(
        description="Build Movens-Live training and validation sessions."
    )
    parser.add_argument("--config", default="configs/train.json", type=Path)
    parser.add_argument("--backbone", type=Path, default=Path("checkpoints/Qwen2.5-Omni-3B"))
    parser.add_argument("--work", type=Path, default=Path("data/duplex/work"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    size = parser.add_mutually_exclusive_group(required=True)
    size.add_argument("--limit", type=int, help="First N sessions per split")
    size.add_argument(
        "--all", action="store_true", help="Prepare all training and validation sessions"
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    root = args.work.resolve()
    config = load_config(args.config)
    from transformers import Qwen2_5OmniProcessor

    processor = Qwen2_5OmniProcessor.from_pretrained(str(args.backbone), local_files_only=True)
    setup(root)
    check_source_access(root)
    from hfd_data.export.replay import SessionReplay

    restore_media(root, args.limit)
    with SessionReplay(root) as replay:
        seen = set()
        for split, total in TOTALS.items():
            stream = sessions(root, replay, split, args.limit, config.data.transform, processor)
            ids = save_split(
                args.output, split, tqdm(stream, desc=split, total=min(total, args.limit or total))
            )
            if seen.intersection(ids):
                raise ValueError("Train and validation share session IDs")
            seen.update(ids)


if __name__ == "__main__":
    main()
