import argparse
import gzip
import hashlib
import json
import shutil
import sqlite3
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

DATASET = "Tinghong-Ye66/Movens-Duplex"
STARTER = "7cdad647623b7b2456283288663d1dfd87c34e60e4c1a78670fcab659db7ca7f"
SIZES = {"train": 258045, "val": 512}


class Release:
    def __init__(self, directory=None, *, revision=None, local_only=False):
        self.directory = None if directory is None else Path(directory)
        self.revision = revision
        self.local_only = local_only
        if local_only and self.directory is None:
            raise ValueError("A local snapshot directory is required")

    def archives(self):
        info = json.loads(self.file("sources.json").read_text(encoding="utf-8"))
        if info.get("dataset") != DATASET:
            raise ValueError("Use the matching Movens-Duplex snapshot")
        if not info.get("archives"):
            raise RuntimeError(
                "This snapshot includes the starter archive only. "
                "Use --limit 1 to prepare the first session from each split."
            )
        return info["archives"]

    def file(self, name):
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid file path: {name}")
        if self.directory is not None:
            local = self.directory / name
            if local.is_file():
                return local
            if self.local_only:
                raise FileNotFoundError(local)
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(DATASET, name, repo_type="dataset", revision=self.revision))
        for parent in path.parents:
            if parent.parent.name == "snapshots" and len(parent.name) == 40:
                self.revision = parent.name
                break
        return path

    def records(self, split, limit=None):
        if split not in SIZES or (limit is not None and limit <= 0):
            raise ValueError("Choose train or val and a positive limit")
        count = 0
        for i in range(8):
            name = f"sessions/{split}-{i:02d}.jsonl.gz"
            with gzip.open(self.file(name)) as stream:
                for line in stream:
                    row = json.loads(line)
                    if row["split"] != split:
                        raise ValueError(f"Wrong split in {name}")
                    yield row
                    count += 1
                    if count == limit:
                        return
        if count != SIZES[split]:
            raise ValueError(f"Incomplete split {split}: {count}")

    def starter(self, root):
        archive = self.file("starter.tar.gz")
        if checksum(archive) != STARTER:
            raise ValueError("Unexpected starter archive. Use matching code and annotations.")
        extract(archive, root)

    def restore(self, root, index, *, kind=None, selected=None):
        archives = self.archives()
        pending = defaultdict(dict)
        missing = None if selected is None else set(selected)
        with gzip.open(self.file(index)) as f:
            for line in f:
                row = json.loads(line)
                name = row["path"]
                if kind and not name.startswith(f"dataset/{kind}/"):
                    continue
                if missing is not None:
                    if name not in missing:
                        continue
                    missing.remove(name)
                if row["shard"] not in archives:
                    raise ValueError(f"Archive absent from release: {row['shard']}")
                dest = destination(root, name)
                if not dest.is_file() or dest.stat().st_size != row["bytes"]:
                    pending[row["shard"]][name] = row["bytes"]
        if missing:
            raise ValueError(f"Missing index entry: {min(missing)}")
        for i, (name, wanted) in enumerate(sorted(pending.items()), 1):
            print(f"[{i}/{len(pending)}] {name}", flush=True)
            archive = self.file(name)
            if checksum(archive) != archives[name]:
                raise ValueError(f"Invalid archive: {name}")
            extract(archive, root, wanted)


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def destination(root, name):
    if not name.startswith("dataset/") or ".." in Path(name).parts:
        raise ValueError(f"Invalid asset path: {name}")
    dest = root / name
    if not dest.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Asset outside the workspace: {name}")
    return dest


def extract(archive, root, wanted=None):
    pending = None if wanted is None else dict(wanted)
    with tarfile.open(archive, "r:*") as stream:
        for item in stream:
            if pending is not None and item.name not in pending:
                continue
            dest = destination(root, item.name)
            if not item.isfile() or (pending is not None and item.size != pending.pop(item.name)):
                raise ValueError(f"Invalid member: {item.name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
                path = Path(temp.name)
                try:
                    with stream.extractfile(item) as src:
                        shutil.copyfileobj(src, temp)
                    temp.close()
                    path.replace(dest)
                finally:
                    path.unlink(missing_ok=True)
            if pending == {}:
                break
    if pending:
        raise ValueError(f"Missing {min(pending)} in {archive.name}")


def records(split="train"):
    release = Release(Path(__file__).resolve().parent, local_only=True)
    yield from release.records("val" if split == "validation" else split)


def build(root, splits, release):
    folder = root / "dataset/merged/movens_duplex"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        base = Path(tmp)
        db = sqlite3.connect(base / "index.sqlite3")
        try:
            db.execute(
                "CREATE TABLE sessions (ordinal INTEGER PRIMARY KEY, split TEXT, shard TEXT, byte_offset INTEGER, byte_length INTEGER)"
            )
            count = 0
            for split in splits:
                start = count
                for i in range(8):
                    name = f"{split}-{i:02d}.jsonl"
                    with (
                        gzip.open(release.file("sessions/" + name + ".gz")) as src,
                        (base / name).open("wb") as dst,
                    ):
                        for line in src:
                            if json.loads(line)["split"] != split:
                                raise ValueError(f"Unexpected split in {name}")
                            db.execute(
                                "INSERT INTO sessions VALUES (?,?,?,?,?)",
                                (count, split, name, dst.tell(), len(line)),
                            )
                            dst.write(line)
                            count += 1
                if count - start != SIZES[split]:
                    raise ValueError(f"Incomplete split: {split}")
                print(split, count - start)
            db.execute("CREATE INDEX by_split ON sessions (split,ordinal)")
            db.commit()
        finally:
            db.close()
        for file in base.glob("*.jsonl"):
            file.replace(folder / file.name)
        (base / "index.sqlite3").replace(folder / "index.sqlite3")


def main():
    parser = argparse.ArgumentParser(description="Inspect or unpack Movens-Duplex.")
    parser.add_argument("command", choices=["example", "index", "starter", "media", "sources"])
    parser.add_argument("--split", choices=["train", "val", "all"], default="all")
    parser.add_argument("--root", type=Path, default=Path("work"))
    parser.add_argument("--archive-root", type=Path)
    parser.add_argument("--kind", choices=["audio", "videos", "all"], default="all")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    splits = list(SIZES) if args.split == "all" else [args.split]
    release = Release(directory, local_only=True)
    if args.command == "index":
        build(args.root, splits, release)
    elif args.command == "example":
        for split in splits:
            row = next(release.records(split))
            print(split, row["id"], row["session"]["duration_seconds"], row.get("task_pair"))
    else:
        archives = Release(args.archive_root or directory, local_only=args.archive_root is not None)
        if args.command == "starter":
            archives.starter(args.root)
        elif args.command == "media":
            archives.restore(
                args.root, "media.jsonl.gz", kind=None if args.kind == "all" else args.kind
            )
        else:
            archives.restore(args.root, "source_assets.jsonl.gz")


if __name__ == "__main__":
    main()
