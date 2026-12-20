import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from .live_multimodal_overlay import live_audio_packet

STEP_FIELDS = (
    "source_audio_key",
    "phase",
    "control_label",
    "control_token",
    "control_transition",
    "action_control_labels",
    "update_semantic_cache",
    "step_index",
    "frame_id",
    "semantic_frame_id",
    "semantic_window_index",
    "action_substep",
    "turn_index",
    "interaction_mode",
    "motion_duration_target_seconds",
    "motion_duration_target_mask",
    "latest_instruction_text",
    "latest_instruction_target_mask",
    "instruction_memory_text",
    "instruction_memory_slot",
    "instruction_memory_target_mask",
    "control_progress",
    "previous_control_label",
)


def speech_packet(step, camera):
    index = step["semantic_window_index"]
    packet = live_audio_packet(
        step["stream_input_features"], step["stream_feature_attention_mask"], index
    )
    if (
        camera["packet_index"] != index
        or abs(camera["available_seconds"] - packet["available_seconds"]) > 1e-6
    ):
        raise ValueError(f"Audio and video disagree at packet {index}")
    images = [image for image in camera["images"] if image is not None]
    packet["camera_count"] = len(images)
    if images:
        frames = np.stack(images)
        if frames.shape[1:] != (224, 224, 3) or frames.dtype != np.uint8:
            raise ValueError(f"Unexpected camera frames at packet {index}")
        packet["native_visual"] = {"frames": frames, "count": len(images), "index": index}
    answer = camera["answer_text_target"]
    packet["reply_label"] = int(camera.get("audio_reply_label", bool(answer)))
    packet["answer_text_loss_mask"] = bool(camera.get("answer_text_loss_mask", True))
    packet["answer_target"] = answer if packet["answer_text_loss_mask"] else ""
    return packet


def prepare_session(record, source, cameras, transform, processor):
    uid = record["id"]
    recipe = record["session"]
    if recipe["session_id"] != source["source_id"] or recipe.get("dense_steps") not in (
        None,
        len(source["steps"]),
    ):
        raise ValueError(f"Replayed session differs from annotation {uid}")
    result = {
        k: v
        for k, v in source.items()
        if k not in ("steps", "visual_duplex_input", "visual_duplex_target", "hfd_streaming_vqa")
    }
    steps, packets = [], []
    cameras = iter(cameras)
    for i, raw in enumerate(source["steps"]):
        if raw["step_index"] != i or raw["source_id"] != source["source_id"]:
            raise ValueError(f"Invalid step {i} for {uid}")
        item = transform.field(transform.repack(dict(raw)))
        if raw["update_semantic_cache"]:
            if raw["semantic_window_index"] != len(packets):
                raise ValueError(f"Nonsequential window at step {i} for {uid}")
            item = transform.model(item, vlm_processor=processor, no_aug=True)
        item.pop("motion_dir", None)
        item.update((k, raw[k]) for k in STEP_FIELDS if k in raw)
        item["source_id"] = uid
        if raw["update_semantic_cache"]:
            camera = next(cameras, None)
            if camera is None:
                raise ValueError(f"Missing camera packet for {uid} at step {i}")
            packets.append(speech_packet(item, camera))
        steps.append(item)
    if (
        not packets
        or next(cameras, None) is not None
        or recipe.get("semantic_windows") not in (None, len(packets))
    ):
        raise ValueError(f"Packet count differs from annotation {uid}")
    result.update(
        source_id=uid, source_modality="speech_visual_qa", steps=steps, speech_packets=packets
    )
    return result


def save_split(output, split, sessions):
    output = Path(output)
    folder = output / split
    folder.mkdir(parents=True, exist_ok=True)
    ids = set()
    manifest = output / f"{split}.jsonl"
    with tempfile.NamedTemporaryFile(dir=output, mode="w", delete=False) as out:
        tmp = Path(out.name)
        try:
            for record, build in sessions:
                uid = record["id"]
                if record["split"] != split or uid in ids or not uid.isalnum():
                    raise ValueError(f"Unexpected session {uid} in {split}")
                ids.add(uid)
                path = folder / uid[:2] / f"{uid}.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                count = record["session"].get("dense_steps")
                if path.is_file() and count is None:
                    cached = torch.load(path, mmap=True, weights_only=False, map_location="cpu")
                    if cached["source_id"] != uid:
                        raise ValueError(f"Unexpected session in {path}")
                    count = len(cached["steps"])
                    del cached
                if not path.is_file():
                    sample = build()
                    count = len(sample["steps"])
                    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as data:
                        try:
                            torch.save(sample, data)
                            data.close()
                            os.replace(data.name, path)
                        finally:
                            Path(data.name).unlink(missing_ok=True)
                    del sample
                row = {
                    "id": uid,
                    "path": path.relative_to(output).as_posix(),
                    "steps": count,
                }
                out.write(json.dumps(row) + "\n")
            if not ids:
                raise ValueError(f"No sessions in {split}")
            out.close()
            os.replace(tmp, manifest)
        finally:
            tmp.unlink(missing_ok=True)
    return ids
