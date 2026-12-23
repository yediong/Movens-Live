"""Export all final intervals, including unknown, in seconds and original source frames."""

import json
import math
from pathlib import Path
import adapter as h

W = Path(h.CONFIG["work"])
root = W / "recovery_v2/final/hfd/sessions"
out = W / "report"
out.mkdir(exist_ok=True)
rows = []
for s in h.lines(h.ROOT / "gt_inputs.jsonl"):
    sid = s["id"]
    f = root / sid / "forced.json"
    if not f.exists():
        raise ValueError("Final session missing: " + sid)
    v = h.read(f)
    base = h.read(W / "hfd/sessions" / sid / "hybrid.json")
    fps = base["source_fps"]
    frames = base["source_frames"]
    for seg in v["segments"] + v["technical_unknown"]:
        rows.append(
            dict(
                session_id=sid,
                source_fps=fps,
                **seg,
                source_start_frame=int(math.floor(seg["start"] * fps)),
                source_end_frame_exclusive=min(frames, int(math.ceil(seg["end"] * fps))),
            )
        )
path = out / "action_boundaries.jsonl"
temp = path.with_suffix(".partial")
temp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
temp.replace(path)
print("BOUNDARIES", len(rows), str(path))
