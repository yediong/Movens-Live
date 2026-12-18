import hashlib
import json
from pathlib import Path

import numpy as np

BACKBONE = "Qwen/Qwen2.5-Omni-3B"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as src:
        for chunk in iter(lambda: src.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_pose(pose):
    pose = np.asarray(pose, dtype=np.float32)
    if pose.shape != (36,) or not np.isfinite(pose).all():
        raise ValueError("A pose must contain 29 finite joints, xyz and a quaternion in wxyz order")
    if np.linalg.norm(pose[32:]) < 1e-8:
        raise ValueError("Zero root quaternion")
    return pose


def check_export(folder):
    from safetensors import safe_open
    from .config.io import load_config

    folder = Path(folder)
    manifest = json.loads((folder / "checkpoint.json").read_text())
    if manifest["format"] != "movens_live_v1" or not manifest.get("inference_only"):
        raise ValueError("Expected a Movens-Live inference export")
    config = load_config(folder / "config.json")
    if config.model.model_name_or_path != manifest["base_model"]:
        raise ValueError("Backbone name differs from the checkpoint manifest")
    check_pose(np.load(folder / "initial_state.npy", allow_pickle=False))
    weights = folder / "model.safetensors"
    if weights.stat().st_size != manifest["weight_bytes"]:
        raise ValueError("Weight file size differs from checkpoint.json")
    if sha256(weights) != manifest["weight_sha256"]:
        raise ValueError("Weight checksum differs from checkpoint.json")
    with safe_open(weights, framework="pt", device="cpu") as state:
        count = len(state.keys())
    if not count or count != manifest.get("tensor_count", count):
        raise ValueError("Unexpected tensor count")
    return count


def delta_keys(model):
    cfg = getattr(model, "_staged_model_cfg", None)
    if cfg is None:
        trainable = {
            name
            for name, param in model.named_parameters()
            if name.startswith("vlm_model.") and param.requires_grad
        }
    else:
        depth = len(model.vlm_model.model.layers)
        last = int(cfg.streaming_qwen_trainable_last_layers)
        if not 0 < last <= depth:
            raise ValueError(f"Invalid number of trainable layers for a backbone of depth {depth}")
        prefixes = tuple(f"vlm_model.model.layers.{i}." for i in range(depth - last, depth))
        if cfg.streaming_qwen_train_final_norm:
            prefixes += ("vlm_model.model.norm.",)
        trainable = {name for name, _ in model.named_parameters() if name.startswith(prefixes)}
    qa = getattr(model, "qa_model", None)
    speech = set() if qa is None else {"qa_model." + key for key in qa.delta_keys}
    return {
        key
        for key in model.state_dict()
        if key in speech or key in trainable or not key.startswith(("qa_model.", "vlm_model."))
    }
