import gzip
import io
import json
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest

from movens_live.data.duplex import DATASET, Release, checksum, extract
from movens_live.data.prepare import prepare_session, save_split, speech_packet
from movens_live.data.prepared import PreparedSessions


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


def test_restore_only_selected_media(tmp_path):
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
    (tmp_path / "sources.json").write_text(
        json.dumps({"dataset": DATASET, "archives": {"part.tar": checksum(tmp_path / "part.tar")}})
    )
    source = Release(tmp_path, local_only=True)
    selected = {f"dataset/{name}" for name in ("v.mp4", "in.wav", "out.wav")}
    source.restore(root, "media.jsonl.gz", selected=selected)
    (tmp_path / "part.tar").unlink()
    source.restore(root, "media.jsonl.gz", selected=selected)
    got = {p.name: p.read_bytes() for p in (root / "dataset").iterdir()}
    assert got == {k: v for k, v in media.items() if k != "other.wav"}
    with pytest.raises(ValueError, match="Missing index entry"):
        source.restore(root, "media.jsonl.gz", selected={"dataset/missing.wav"})


def test_official_download_and_snapshot(monkeypatch, tmp_path):
    import huggingface_hub

    revision = "a" * 40

    def fetch(repo, name, **kwargs):
        assert repo == DATASET and kwargs["repo_type"] == "dataset"
        assert kwargs.get("token") is not False
        expected = "main" if name == "starter.tar.gz" else revision
        assert kwargs["revision"] == expected
        return tmp_path / "snapshots" / revision / name

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    release = Release(revision="main")
    release.file("starter.tar.gz")
    release.file("sessions/train-00.jsonl.gz")
    local = Release(tmp_path, local_only=True)
    with pytest.raises(FileNotFoundError):
        local.file("starter.tar.gz")
    with pytest.raises(ValueError):
        local.file("../outside")
    (tmp_path / "sources.json").write_text(json.dumps({"dataset": DATASET}))
    with pytest.raises(RuntimeError, match="--limit 1"):
        local.archives()


@pytest.mark.parametrize("name", ["dataset/../../outside", "/absolute", "dataset/link"])
def test_archive_containment(tmp_path, name):
    path = tmp_path / "bad.tar"
    with tarfile.open(path, "w") as stream:
        member = tarfile.TarInfo(name)
        if name.endswith("link"):
            member.type = tarfile.SYMTYPE
            member.linkname = "../../outside"
        stream.addfile(member)
    with pytest.raises(ValueError):
        extract(path, tmp_path / "work")
    assert not (tmp_path / "outside").exists()


def test_wrong_split_and_invalid_archive(tmp_path):
    p = tmp_path / "sessions"
    p.mkdir()
    with gzip.open(p / "val-00.jsonl.gz", "wt") as stream:
        stream.write(json.dumps({"split": "train"}))
    source = Release(tmp_path, local_only=True)
    with pytest.raises(ValueError, match="Wrong split"):
        next(source.records("val", 1))
    (tmp_path / "starter.tar.gz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="starter"):
        source.starter(tmp_path / "work")


def test_causal_camera_and_answer():
    from movens_live.data.replay.overlay import camera_packet, text_at

    packet = camera_packet(0, video_offset=0.125, duration=3.0, source_fps=5)
    assert [f["source_frame_index"] for f in packet["frames"]] == [None, 0, 0, 1, 1]
    row = {
        "duplex": {
            "targets": [
                {
                    "start": 0.8,
                    "end": 1.3,
                    "source_start": 0,
                    "source_end": 0.5,
                    "audio": {"duration_seconds": 0.5, "text": "a computer"},
                }
            ]
        }
    }
    assert text_at(row, 0.6) == ""
    assert text_at(row, 1.0) == "a computer"
    assert text_at(row, 1.3) == ""
    row["duplex"]["targets"][0]["source_end"] = 0.3
    assert text_at(row, 1.0) == ""
