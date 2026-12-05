import json
from pathlib import Path
import torch
from torch.utils.data import Dataset


class PreparedSessions(Dataset):
    """Ordered full sessions with dense motion targets and 0.4 s AV packets."""

    def __init__(self, root, split, motion_only=False):
        self.motion_only = motion_only and split == "train"
        self.root = Path(root)
        self.rows = [
            json.loads(line)
            for line in (self.root / f"{split}.jsonl").read_text().splitlines()
            if line.strip()
        ]
        self.records = [{"filename": row["id"]} for row in self.rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        source = torch.load(
            self.root / self.rows[index]["path"], map_location="cpu", weights_only=False, mmap=True
        )

        if self.motion_only:
            from movens_live.training.motion_finetune import weight_listening

            source = weight_listening(source)
        return source

    def estimated_stream_steps(self, index):
        return int(self.rows[index]["steps"])

    def source_modality(self, index):
        return "speech_visual_qa"
