import copy
import random
import subprocess
import wave
from pathlib import Path

import numpy as np

from .commands import FullDuplexAudioCommandDataset
from .interference import PROFILES, file_hash, replace_microphone, verify_primitive
from .overlay import camera_packet, compose, text_at
from .paths import asset_path
from .recipe import RECIPE
from .timeline import timeline
from .video import FrameReader


def checked_audio(root, info):
    path = asset_path(root, info["audio_path"])
    if file_hash(path) != info["sha256"]:
        raise ValueError(f"Recording differs from its annotation: {path}")
    with wave.open(str(path)) as audio:
        if (audio.getframerate(), audio.getnframes(), audio.getnchannels()) != (
            info["sample_rate"],
            info["sample_count"],
            1,
        ):
            raise ValueError(f"Unexpected WAV header: {path}")
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "2",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ],
        timeout=60,
    )
    return np.frombuffer(raw, dtype="<f4").copy()


def cameras(root, row, source):
    count = sum(step["update_semantic_cache"] for step in source["steps"])
    if not row["has_visual_overlay"]:
        for i in range(count):
            yield {
                "packet_index": i,
                "available_seconds": 0.6 + 0.4 * i,
                "images": [],
                "answer_text_target": "",
                "answer_text_loss_mask": False,
                "audio_reply_label": 0,
            }
        return
    video = row["video"]
    path = asset_path(root, video["video_path"])
    if file_hash(path) != video["video_sha256"]:
        raise ValueError(f"Video differs from its annotation: {path}")
    with FrameReader(path) as reader:
        for i in range(count):
            packet = camera_packet(
                i,
                video_offset=row["timing"]["video_offset"],
                duration=video["duration_seconds"],
                source_fps=video["fps"],
                source_frame_offset=video.get("source_frame_offset", 0),
            )
            packet["images"] = [
                reader.get(f["source_frame_index"]) if f["valid"] else None
                for f in packet["frames"]
            ]
            at = packet["available_seconds"]
            packet["answer_text_target"] = text_at(row, at)
            packet["answer_text_loss_mask"] = bool(packet["answer_text_target"])
            packet["audio_reply_label"] = int(
                any(event["start"] <= at < event["end"] for event in row["duplex"]["targets"])
            )
            yield packet


class SessionReplay:
    def __init__(self, root, split):
        if split not in ("train", "val"):
            raise ValueError("Choose train or val")
        self.root = Path(root).resolve()
        self.assets = self.root / "dataset/sessions/source_assets"
        self.split = split
        self.rows = None
        state, numeric = random.getstate(), np.random.get_state()
        try:
            random.seed(20261022)
            np.random.seed(20261022)
            self.raw = FullDuplexAudioCommandDataset(asset_root=self.assets, split=split, **RECIPE)
        finally:
            random.setstate(state)
            np.random.set_state(numeric)

    def interference(self, row):
        recipe = row["original_recipe"].copy()
        session = row["session"]
        uid = recipe["session_id"]
        if uid != session["original_session_id"] or recipe["session_type"] not in PROFILES:
            raise ValueError("Invalid interference recipe")
        if (
            recipe["mix_metadata"]["status"] != "calibrated"
            or not recipe["mix_metadata"]["background_applied"]
        ):
            raise ValueError(f"Uncalibrated recording: {uid}")
        recipe["interference_intervals"] = [
            {"start_seconds": e["start_sample"] / 16000, "end_seconds": e["end_sample"] / 16000}
            for e in recipe["interference_events"]
        ]
        if self.rows is None:
            self.rows = {int(item["row_id"]): item for item in self.raw.records}
        turns = []
        for turn in recipe["turns"]:
            item = self.rows[int(turn["row_id"])].copy()
            directory = asset_path(self.assets, turn["motion_dir"])
            if (
                item["filename"] != turn["motion_filename"]
                or item["audio_dir"] != turn["audio_dir"]
                or item["motion_dir"] != directory
                or file_hash(asset_path(self.assets, turn["tts_audio_path"]))
                != turn["tts_audio_sha256"]
            ):
                raise ValueError(f"Source mismatch: {uid}")
            stamps = tuple(
                (p.stat().st_size, p.stat().st_mtime_ns)
                for p in (
                    directory / name for name in ("joint_pos.csv", "body_pos.csv", "body_quat.csv")
                )
            )
            verify_primitive(str(directory), turn["motion_sha256"], stamps)
            item.update(
                _session_voice_name=turn["voice_name"],
                _session_voice_variant=recipe["composition_variant_id"],
                _session_composition_variant=recipe["composition_variant_id"],
                _session_composition_salt=recipe["composition_salt"],
                _session_interaction_mode="turn-taking",
                _session_pool_index=0,
                _third_party=True,
            )
            turns.append(item)
        raw = copy.copy(self.raw)
        raw.sessions = (tuple(turns),)
        raw.session_min_turns, raw.session_max_turns = 1, 4
        random.seed(recipe["timeline_seed"])
        source = raw._build_source(0)
        return replace_microphone(
            source, recipe, self.assets / "audio/hfd_third_party_multi_v5/production"
        )

    def load(self, row):
        session = row["session"]
        if row["split"] != self.split or session["upstream_split"] != self.split:
            raise ValueError("Command split differs from the session")
        state, numeric = random.getstate(), np.random.get_state()
        try:
            if "original_session_id" in session:
                source = self.interference(row)
            else:
                random.seed(session["seed"])
                np.random.seed(session["seed"])
                source = self.raw[session["dataset_index"]]
        finally:
            random.setstate(state)
            np.random.set_state(numeric)
        actual = timeline(
            source,
            split=self.split,
            seed=session["seed"],
            output_speech_intervals=session["output_speech_intervals"],
            output_audit=session["output_speech_audit"],
        )
        for key, value in actual.items():
            equal = value == session[key]
            if session.get("index_method") == "frozen_timeline_metadata_v1" and key in {
                "duration_seconds",
                "input_speech_intervals",
                "protected_intervals",
                "motion_intervals",
            }:
                left, right = np.asarray(value), np.asarray(session[key])
                equal = left.shape == right.shape and np.allclose(left, right, rtol=0, atol=1e-9)
            if not equal:
                raise ValueError(f"Session {row['id']} differs in {key}")
        if row["has_visual_overlay"]:
            source = compose(source, row, lambda info: checked_audio(self.root, info))
        return source
