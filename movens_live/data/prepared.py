import json
from pathlib import Path
import torch
from torch.utils.data import Dataset


class PreparedSessions(Dataset):
    def __init__(self, root, split):
        self.root = Path(root).resolve()
        manifest = self.root / f"{split}.jsonl"
        if not manifest.is_file():
            raise FileNotFoundError(f"Missing {manifest}. See docs/data.md for prepared sessions.")
        self.rows = []
        ids = set()
        for number, line in enumerate(manifest.read_text().splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not {"id", "path", "steps"} <= row.keys():
                raise ValueError(f"{manifest}:{number} requires id, path and steps")
            if not isinstance(row["id"], str) or not row["id"] or row["id"] in ids:
                raise ValueError(f"Missing or duplicate session ID at {manifest}:{number}")
            if type(row["steps"]) is not int or row["steps"] < 1:
                raise ValueError(f"Expected positive step count at {manifest}:{number}")
            path = Path(row["path"])
            if path.is_absolute() or ".." in path.parts or path.suffix != ".pt":
                raise ValueError(f"Expected a relative .pt path inside {self.root}")
            ids.add(row["id"])
            self.rows.append(row)
        if not self.rows:
            raise ValueError(f"Empty session manifest: {manifest}")
        self.records = [{"filename": row["id"]} for row in self.rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = (self.root / row["path"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Session path points outside {self.root}")
        source = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if str(source["source_id"]) != row["id"] or len(source["steps"]) != row["steps"]:
            raise ValueError(f"Session ID or step count does not match the manifest: {row['id']}")
        if source.get("source_modality") != self.source_modality(index):
            raise ValueError(f"Unexpected session modality for {row['id']}")
        return source

    def estimated_stream_steps(self, index):
        return self.rows[index]["steps"]

    def source_modality(self, index):
        return "speech_visual_qa"
