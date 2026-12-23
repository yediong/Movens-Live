"""Exact original pack math; uniform canonical session/window inputs."""

from pathlib import Path
import os
import numpy as np
from hfd_bench.motion_io import resample_qpos


def common(rows, maxframes, joint_names):
    n = len(rows)
    lengths = np.asarray(
        [
            int(np.floor((r["gt_frame_range_50hz"][1] - r["gt_frame_range_50hz"][0] - 1) * 30 / 50))
            + 1
            for r in rows
        ],
        np.int32,
    )
    assert maxframes == max(lengths)
    return dict(
        fps=np.full(n, 30, np.float32),
        sample_id=np.asarray([r["event_id"] for r in rows]),
        joint_names=joint_names,
        captions=np.asarray([r["caption"] for r in rows]),
        dataset=np.full(n, "HFD"),
        dataset_index=np.arange(n, dtype=np.int32),
        lengths=lengths,
        valid=np.arange(maxframes)[None, :] < lengths[:, None],
    )


def fill_stream(q, fps, selected, out, lengths):
    for i, row in selected:
        n = int(lengths[i])
        lo, hi = row["gt_frame_range_50hz"]
        v = resample_qpos(q, fps, lo / 50 + np.arange(n) / 30).astype(np.float32)
        assert len(v) == n and np.isfinite(v).all()
        out[i, :n] = v
        out[i, n:] = v[-1]


def npz(p, **v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + ".partial-" + str(os.getpid()))
    with t.open("wb") as f:
        np.savez_compressed(f, **v)
    t.replace(p)
