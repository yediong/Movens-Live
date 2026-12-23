import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from movens_live.artifacts import BACKBONE, check_export, delta_keys
from movens_live.config.io import load_config
from movens_live.data.prepared import PreparedSessions
from movens_live.runtime.rollout import body_metrics
from movens_live.training.trainer import Trainer
from scripts.render import load_motion
from scripts.check_release import check_data
from scripts.export_checkpoint import export


def write_session(folder, split, name):
    row = {"id": name, "path": f"{split}.pt", "steps": 40}
    (folder / f"{split}.jsonl").write_text(json.dumps(row) + "\n")
    sample = dict(
        source_id=name,
        source_modality="speech_visual_qa",
        interaction_mode="turn_taking",
        action_idle_steps=0,
        action_listen_steps=20,
        action_motion_steps=20,
        idle_steps=0,
        listen_steps=1,
        motion_steps=1,
        speech_packets=[dict(reply_label=0, answer_target="") for _ in range(2)],
        steps=[],
    )
    for i in range(40):
        packet, offset = divmod(i, 20)
        step = dict(
            source_id=name,
            step_index=i,
            semantic_window_index=packet,
            semantic_frame_id=i - offset,
            frame_id=i,
            phase=("listen", "motion")[packet],
            control_label=packet,
            actions=torch.zeros(30, 40),
            raw_actions=torch.zeros(30, 40),
            states=torch.zeros(1, 40),
            actions_mask=torch.ones(30, 40),
            smoothness_context_actions=torch.zeros(2, 40),
            progress=torch.zeros(5),
            future_progress=torch.zeros(30, 5),
            action_control_labels=torch.full((30,), packet),
            action_substep=offset,
            update_semantic_cache=offset == 0,
            motion_duration_target_seconds=0.4,
            motion_duration_target_mask=packet == 1,
            latest_instruction_target_mask=False,
        )
        if not offset:
            step.update(
                stream_input_ids=torch.arange(4),
                stream_attention_mask=torch.ones(4),
                stream_input_features=torch.zeros(128, 63),
                stream_feature_attention_mask=torch.ones(63),
            )
        sample["steps"].append(step)
    torch.save(sample, folder / row["path"])


def test_session_manifest_and_packing(tmp_path):
    write_session(tmp_path, "train", "session-a")
    write_session(tmp_path, "val", "session-b")
    check_data(tmp_path, 0)
    cfg = load_config("configs/train.json")
    cfg.data.prepared_root = str(tmp_path)
    trainer = Trainer.instantiate(cfg, torch.device("cpu"))
    trainer.vlm_processor = None
    train, val = trainer.create_datasets()
    assert train.estimated_stream_steps(0) == len(val[0]["steps"]) == 40
    frames = train[0]["steps"]
    for i in (0, 1, 20):
        packed = trainer._pack_stream_batch([frames[i]])
        assert packed["actions"].shape == (1, 30, 40)
        assert (packed["stream_input_ids"] is not None) == (i % 20 == 0)
    write_session(tmp_path, "val", "session-a")
    with pytest.raises(ValueError, match="share"):
        check_data(tmp_path, 0)


@pytest.mark.parametrize("path", ["../train.pt", "/private/session.pt"])
def test_session_path_must_be_local(tmp_path, path):
    (tmp_path / "train.jsonl").write_text(json.dumps(dict(id="bad", steps=1, path=path)))
    with pytest.raises(ValueError, match="relative"):
        PreparedSessions(tmp_path, "train")


def test_inference_export(tmp_path):
    cfg = json.loads(Path("configs/train.json").read_text())
    cfg["model"]["model_name_or_path"] = "internal-directory/backbone"
    cfg["wandb"]["entity"] = "internal-directory"
    cfg["data"]["prepared_root"] = "internal-directory/data"
    (tmp_path / "run_config.json").write_text(json.dumps(cfg))
    weights = {"layer.weight": torch.arange(8, dtype=torch.bfloat16)}
    save_file(
        weights, str(tmp_path / "model.safetensors"), metadata={"base_model": "internal-directory"}
    )
    pose = np.zeros(36)
    pose[32] = 1
    np.save(tmp_path / "pose.npy", pose)
    args = (tmp_path, tmp_path, tmp_path / "pose.npy", tmp_path / "export")
    dest = export(*args)
    assert check_export(dest) == 1
    assert "internal-directory" not in (dest / "config.json").read_text()
    path = dest / "model.safetensors"
    with safe_open(path, framework="pt") as tensors:
        assert tensors.metadata()["base_model"] == BACKBONE
    torch.testing.assert_close(load_file(path), weights)
    with pytest.raises(FileExistsError):
        export(*args)
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        check_export(dest)


def test_delta_follows_recipe():
    model = torch.nn.Module()
    model._staged_model_cfg = SimpleNamespace(
        streaming_qwen_trainable_last_layers=1, streaming_qwen_train_final_norm=False
    )
    model.vlm_model = torch.nn.Module()
    core = model.vlm_model.model = torch.nn.Module()
    core.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False) for _ in range(3)])
    core.norm = torch.nn.LayerNorm(2)
    assert delta_keys(model) == {"vlm_model.model.layers.2.weight"}
    model._staged_model_cfg.streaming_qwen_train_final_norm = True
    assert len(delta_keys(model)) == 3


def test_rotation_and_time_units():
    reference = np.zeros((5, 36))
    reference[:, 32] = 1
    movement = reference.copy()
    movement[:, 32] = -1
    movement[:, :29] = np.arange(5)[:, None] / 50
    metrics = body_metrics(movement, reference)
    assert metrics["root_rotation_deg"] == 0
    assert metrics["joint_velocity_error_rad_s"] == pytest.approx(1)
    assert metrics["joint_acceleration_error_rad_s2"] == pytest.approx(0)
    movement[:, 32] = 0
    movement[:, 35] = 1
    assert body_metrics(movement, reference)["root_rotation_deg"] == pytest.approx(180)
    with pytest.raises(ValueError, match="rate"):
        body_metrics(movement, reference, fps=0)


@pytest.mark.parametrize("values", [np.zeros((0, 36)), np.zeros((1, 36)), np.full((1, 36), np.nan)])
def test_invalid_replay_inputs(values, tmp_path):
    np.save(tmp_path / "motion.npy", values)
    with pytest.raises(ValueError):
        load_motion(tmp_path / "motion.npy")


def test_motion_quality_dispatch(tmp_path, monkeypatch):
    from scripts import evaluate

    root = tmp_path / "benchmark" / "quality"
    root.mkdir(parents=True)
    (root / "score.py").write_text("raise RuntimeError('unexpected code in data directory')")
    scorer = Path(evaluate.__file__).resolve().parents[1] / "evaluation" / "quality" / "score.py"
    assert scorer.is_file() and (scorer.parent / "tools" / "run_official_batched.py").is_file()
    calls = []
    monkeypatch.setattr(evaluate.subprocess, "run", lambda cmd, check: calls.append((cmd, check)))
    base = [
        "evaluate.py",
        "motion-quality",
        "--benchmark",
        str(root.parent),
        "--source",
        "my predictions",
        "--output",
        "scores",
    ]
    monkeypatch.setattr(evaluate.sys, "argv", base + ["--pack-only"])
    evaluate.main()
    command = [
        evaluate.sys.executable,
        str(scorer),
        "--benchmark",
        str(root.parent.resolve()),
        "--source",
        "my predictions",
        "--output",
        "scores",
    ]
    assert calls == [(command + ["--pack-only"], True)]
    calls.clear()
    options = ["--assets", "assets.json", "--device", "cuda:1"]
    monkeypatch.setattr(evaluate.sys, "argv", base + options)
    evaluate.main()
    assert calls == [(command + options, True)]
