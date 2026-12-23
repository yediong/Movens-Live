import json

import numpy as np
import pytest

from hfd_bench.motion_io import validate_qpos
from hfd_bench.official_execution import batched_official_fk
from paper_table import summarize
from tools.canonical_pack_math import common, fill_stream


def event(i, task, **metrics):
    return {
        "session_id": "case",
        "event_id": str(i),
        "branch": "speech",
        "task": task,
        "metrics": metrics,
        "metric_applicability": dict.fromkeys(metrics, True),
    }


@pytest.fixture
def benchmark(tmp_path):
    (tmp_path / "case_ids.json").write_text(json.dumps(["case"]))
    return tmp_path


def test_rates_and_observed_median(benchmark):
    rows = [
        event(1, "turn-taking", TOR=1),
        event(2, "turn-taking", TOR=0),
        event(3, "turn-taking", TOR=None),
        event(4, "interruption", **{"Stop Latency": 0.1}),
        event(5, "interruption", **{"Stop Latency": 0.9}),
        event(6, "interruption", **{"Stop Latency": 0.3}),
    ]
    result = summarize(rows, "speech", benchmark)
    assert len(result["cells"]) == 14
    cells = {(c["task"], c["metric"]): c for c in result["cells"]}
    rate = cells["turn-taking", "TOR"]
    assert (rate["value"], rate["unit"]) == (50, "percent")
    assert (rate["paper_denominator"], rate["unknown"]) == (2, 1)
    latency = cells["interruption", "Stop Latency"]
    assert (latency["value"], latency["unit"]) == (0.3, "seconds")
    assert latency["paper_denominator"] == 3


def test_motion_unresolved_events(benchmark):
    folder = benchmark / "motion" / "benchmark"
    folder.mkdir(parents=True)
    rows = [
        dict(
            event(i, "pause", TOR_pre=None if i else 0, TOR_post=None if i else 1), branch="motion"
        )
        for i in range(2611)
    ]
    (folder / "events.jsonl").write_text(
        "".join(json.dumps({"event_id": e["event_id"]}) + "\n" for e in rows)
    )
    result = summarize(rows, "motion", benchmark)
    values = {c["metric"]: c for c in result["cells"] if c["task"] == "pause"}
    assert values["TOR_pre"]["value"] == pytest.approx(100 * 2610 / 2611)
    assert values["TOR_post"]["value"] == pytest.approx(100 / 2611)
    assert values["TOR_post"]["paper_denominator"] == 2611
    with pytest.raises(ValueError, match="2,611"):
        summarize(rows[:-1], "motion", benchmark)


def test_reject_repeated_events(benchmark):
    row = event(1, "turn-taking", TOR=1)
    with pytest.raises(ValueError, match="duplicate"):
        summarize([row, row], "speech", benchmark)


def test_reject_mismatched_track(benchmark):
    with pytest.raises(ValueError, match="Unexpected"):
        summarize([event(1, "turn-taking", TOR=1)], "motion", benchmark)


@pytest.mark.parametrize("q", [np.zeros((2, 36)), np.ones((1, 35)), np.full((1, 36), np.nan)])
def test_invalid_poses(q):
    with pytest.raises(ValueError):
        validate_qpos(q)


def test_motion_window_clock_and_padding():
    qpos = np.zeros((101, 36))
    qpos[:, 0] = np.arange(len(qpos)) / 50
    qpos[:, 3] = 1
    windows = [
        dict(gt_frame_range_50hz=[0, 51], event_id="first", caption="a"),
        dict(gt_frame_range_50hz=[50, 76], event_id="second", caption="b"),
    ]
    meta = common(windows, 31, np.arange(29))
    result = np.empty((2, 31, 36), dtype=np.float32)
    fill_stream(qpos, 50, list(enumerate(windows)), result, meta["lengths"])
    assert meta["lengths"].tolist() == [31, 16]
    np.testing.assert_allclose(result[0, :, 0], np.arange(31) / 30)
    np.testing.assert_allclose(result[1, :16, 0], 1 + np.arange(16) / 30)
    np.testing.assert_allclose(result[1, 16:, 0], 1.5)
    assert not meta["valid"][1, 16:].any()


def test_forward_kinematics_preserves_sample_order():
    import torch

    calls = []

    def fk(poses, key, *, kinematics):
        calls.append(len(poses))
        return poses[..., key] + kinematics

    q = torch.arange(35 * 2 * 36).reshape(35, 2, 36)
    result = batched_official_fk(fk, chunk_size=16)(q, 2, kinematics=3)
    assert calls == [16, 16, 3]
    torch.testing.assert_close(result, q[..., 2] + 3)
