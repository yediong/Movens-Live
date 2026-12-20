import gzip
import io
import json
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest

from movens_live.data.prepare import prepare_session, save_split, speech_packet
from movens_live.data.prepared import PreparedSessions
from scripts import prepare_data


def audio_step():
    return {
        "step_index": 0,
        "source_id": "original",
        "update_semantic_cache": True,
        "semantic_window_index": 0,
        "stream_input_features": np.zeros((1, 128, 40), dtype=np.float32),
        "stream_feature_attention_mask": np.ones((1, 40), dtype=np.int32),
    }


def camera_packet():
    return {
        "packet_index": 0,
        "available_seconds": 0.6,
        "images": [None, np.zeros((224, 224, 3), dtype=np.uint8)],
        "audio_reply_label": 1,
        "answer_text_target": "a computer",
        "answer_text_loss_mask": False,
    }


def test_packet_alignment_and_masking():
    step, camera = audio_step(), camera_packet()
    packet = speech_packet(step, camera)
    assert packet["native_visual"]["frames"].shape == (1, 224, 224, 3)
    assert packet["camera_count"] == 1
    assert packet["reply_label"] == 1
    assert not packet["answer_text_loss_mask"] and packet["answer_target"] == ""
    camera.update(images=[], answer_text_loss_mask=True)
    packet = speech_packet(step, camera)
    assert packet["answer_target"] == "a computer"
    assert packet["camera_count"] == 0 and "native_visual" not in packet
    for change in ({"packet_index": 1}, {"available_seconds": 0.61}):
        with pytest.raises(ValueError, match="disagree"):
            speech_packet(step, camera | change)


def test_replay_without_explicit_counts():
    record = {"id": "abc", "session": {"session_id": "original"}}
    source = {
        "source_id": "original",
        "steps": [audio_step()],
        "visual_duplex_target": {"private": 1},
    }
    transform = SimpleNamespace(repack=dict, field=dict, model=lambda item, **kwargs: item)
    sample = prepare_session(record, source, [camera_packet()], transform, None)
    assert sample["source_id"] == sample["steps"][0]["source_id"] == "abc"
    assert "visual_duplex_target" not in sample
    with pytest.raises(ValueError, match="Missing camera"):
        prepare_session(record, source, [], transform, None)
    with pytest.raises(ValueError, match="Packet count"):
        prepare_session(record, source, [camera_packet()] * 2, transform, None)
    record["session"]["dense_steps"] = 2
    with pytest.raises(ValueError, match="annotation"):
        prepare_session(record, source, [camera_packet()], transform, None)


@pytest.mark.parametrize("recipe", [{}, {"dense_steps": 1}])
def test_resume_and_preserve_manifest(tmp_path, recipe):
    record = {"id": "abc", "split": "train", "session": recipe}
    sample = {"source_id": "abc", "source_modality": "speech_visual_qa", "steps": [audio_step()]}

    def fail():
        raise RuntimeError("interrupted")

    save_split(tmp_path, "train", [(record, lambda: sample)])
    assert save_split(tmp_path, "train", [(record, fail)]) == {"abc"}
    data = PreparedSessions(tmp_path, "train")
    assert data.estimated_stream_steps(0) == 1 and data[0]["source_id"] == "abc"
    previous = (tmp_path / "train.jsonl").read_bytes()
    with pytest.raises(RuntimeError, match="interrupted"):
        save_split(tmp_path, "train", [(record, fail), (record | {"id": "def"}, fail)])
    with pytest.raises(ValueError, match="Unexpected session"):
        save_split(tmp_path, "train", [(record, fail)] * 2)
    assert (tmp_path / "train.jsonl").read_bytes() == previous


def test_restore_only_selected_media(tmp_path, monkeypatch):
    root = tmp_path / "work"
    media = {"v.mp4": b"video", "in.wav": b"in", "out.wav": b"out", "other.wav": b"other"}
    with (
        tarfile.open(tmp_path / "part.tar", "w") as archive,
        gzip.open(tmp_path / "media.jsonl.gz", "wt") as index,
    ):
        for path, value in media.items():
            name = "dataset/" + path
            member = tarfile.TarInfo(name)
            member.size = len(value)
            archive.addfile(member, io.BytesIO(value))
            row = {"path": name, "bytes": len(value), "shard": "part.tar"}
            index.write(json.dumps(row) + "\n")
    sample = {
        "has_visual_overlay": True,
        "video": {"video_path": "dataset/v.mp4"},
        "duplex": {
            "inputs": [{"audio": {"audio_path": "dataset/in.wav"}}],
            "targets": [{"audio": {"audio_path": "dataset/out.wav"}}],
        },
    }
    monkeypatch.setattr(prepare_data, "download", lambda repo, path: tmp_path / path)
    monkeypatch.setattr(prepare_data, "records", lambda split, limit: [sample])
    prepare_data.restore_media(root, limit=1)
    (tmp_path / "part.tar").unlink()
    prepare_data.restore_media(root, limit=1)
    got = {p.name: p.read_bytes() for p in (root / "dataset").iterdir()}
    assert got == {k: v for k, v in media.items() if k != "other.wav"}


def test_check_source_access_before_media(tmp_path, monkeypatch):
    monkeypatch.delenv("HFD_OFFLINE", raising=False)
    index = tmp_path / "dataset/source/hfd_store"
    index.mkdir(parents=True)
    (index / "revision.json").write_text(json.dumps({"repo": "test/source", "revision": "a" * 40}))

    def missing(url, **kwargs):
        assert "test/source" in url and kwargs["token"] is True
        raise prepare_data.LocalTokenNotFoundError("login required")

    monkeypatch.setattr(prepare_data, "get_hf_file_metadata", missing)
    with pytest.raises(RuntimeError, match="hf auth login"):
        prepare_data.check_source_access(tmp_path)
    monkeypatch.setenv("HFD_OFFLINE", "1")
    prepare_data.check_source_access(tmp_path)
