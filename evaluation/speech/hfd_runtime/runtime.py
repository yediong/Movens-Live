"""Record actual media and release deferred questions only after emitted PCM."""

from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
from collections import deque

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from .controller import Controller, INPUT_SR, OUTPUT_SR


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    p = path.with_suffix(path.suffix + ".partial")
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    p.replace(path)


def voiced_spans(wave, sr):
    import webrtcvad

    wave = np.asarray(wave, np.float32).reshape(-1)
    if sr != INPUT_SR:
        g = math.gcd(sr, INPUT_SR)
        wave = resample_poly(wave, INPUT_SR // g, sr // g)
    pcm = (np.clip(wave, -1, 1) * 32767).astype("<i2")
    detector = webrtcvad.Vad(2)
    step = INPUT_SR // 50
    spans = []
    for start in range(0, len(pcm), step):
        frame = pcm[start : start + step]
        if len(frame) < step:
            frame = np.pad(frame, (0, step - len(frame)))
        if detector.is_speech(frame.tobytes(), INPUT_SR):
            a, b = start / INPUT_SR, min(start + step, len(pcm)) / INPUT_SR
            if spans and abs(spans[-1][1] - a) < 1e-8:
                spans[-1][1] = b
            else:
                spans.append([a, b])
    return spans


def input_waves(base, inputs):
    waves = {}
    for i, item in enumerate(inputs):
        p = base / item["audio_path"]
        assert sha(p) == item["audio_sha256"], p
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        x = x.mean(1)
        lo = round(item.get("source_start", 0) * sr)
        hi = round(item["source_end"] * sr) if item.get("source_end") is not None else len(x)
        x = x[lo:hi]
        if sr != INPUT_SR:
            g = math.gcd(sr, INPUT_SR)
            x = resample_poly(x, INPUT_SR // g, sr // g)
        x = np.asarray(x * item.get("gain", 1), np.float32)
        assert abs(len(x) / INPUT_SR - (item["end"] - item["start"])) < 0.002, (i, item)
        waves[i] = x
    return waves


class VideoFrames:
    def __init__(self, path):
        import av

        self.container = av.open(str(path))
        self.stream = self.container.streams.video[0]
        self.frames = self.container.decode(self.stream)
        self.pending = next(self.frames)
        self.last = None
        self.last_time = None
        self.recent = deque(maxlen=32)

    def at(self, t):
        while self.pending is not None and float(self.pending.time or 0) <= t + 1e-8:
            self.last = self.pending.to_image().convert("RGB")
            self.last_time = float(self.pending.time or 0)
            self.recent.append((self.last_time, self.last))
            self.pending = next(self.frames, None)
        if self.last is None:
            assert self.pending is not None and float(self.pending.time or 0) <= t + 1e-8
        candidates = [(pts, image) for pts, image in self.recent if pts <= t + 1e-8]
        assert candidates, "Requested frame is no longer in the recent causal window"
        pts, image = candidates[-1]
        return image, pts

    def close(self):
        self.container.close()


class Runtime:
    def __init__(
        self,
        manifest_path,
        row,
        folder,
        model,
        *,
        input_block_seconds=0.02,
        wait_seconds=30.0,
        detection_seconds=0.06,
    ):
        self.base = Path(manifest_path).resolve().parent.parent
        self.row = row
        self.folder = Path(folder)
        self.model = model
        self.folder.mkdir(parents=True, exist_ok=True)
        if any((self.folder / n).exists() for n in ("results.json", "chunks.jsonl", "status.json")):
            archive = self.folder / "previous_attempts" / str(time.time_ns())
            archive.mkdir(parents=True)
            for name in (
                "results.json",
                "chunks.jsonl",
                "status.json",
                "assistant_audio.wav",
                "dynamic_input.wav",
                "packets",
                "concurrency_trace.json",
                "roma_live_status.json",
            ):
                previous = self.folder / name
                if previous.exists():
                    shutil.move(str(previous), str(archive / name))
        (self.folder / "packets").mkdir(exist_ok=True)
        adapter_path = self.base / row["adapter"]
        self.adapter = json.loads(adapter_path.read_text())
        mi = self.adapter["model_input"]
        self.video = self.base / row["video"]
        assert sha(self.video) == row["model_input_sha256"]
        self.inputs = mi["inputs"]
        self.controller = Controller(
            dict(
                inputs=self.inputs,
                pairs=mi.get("pairs", []),
                original_duration=mi["duration_seconds"],
            ),
            input_waves(self.base, self.inputs),
            wait_seconds=wait_seconds,
            detection_seconds=detection_seconds,
            input_block_seconds=input_block_seconds,
        )
        self.block_seconds = input_block_seconds
        self.video_frames = VideoFrames(self.video)
        self.records = []
        self.text_events = []
        self.input_records = []
        self.started = time.monotonic()
        self.audio = sf.SoundFile(
            self.folder / "dynamic_input.wav",
            mode="w",
            samplerate=INPUT_SR,
            channels=1,
            subtype="FLOAT",
        )
        self.packets = []
        self.closed = False
        self.unassigned_text = []
        self.native_stop_events = []
        atomic(
            self.folder / "status.json",
            dict(state="running", sample_id=row["sample_id"], model=model),
        )

    def input(self, start, end):
        self.controller.expire(start)
        x = self.controller.input_block(start, end)
        assert np.isfinite(x).all()
        self.audio.write(x)
        image, pts = self.video_frames.at(end)
        assert pts <= end + 1e-8
        self.input_records.append(
            dict(
                input_start=start,
                input_end=end,
                frame_source_time=pts,
                input_pcm_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
            )
        )
        return x, image, pts

    def text(self, text, *, input_cutoff=None, associate_with_next_audio=True):
        if text:
            self.text_events.append(
                dict(
                    text=text,
                    input_cutoff=self.controller.consumed_until
                    if input_cutoff is None
                    else input_cutoff,
                    wall_seconds=time.monotonic() - self.started,
                )
            )
            if associate_with_next_audio:
                self.unassigned_text.append(text)

    def output(
        self,
        wave,
        sr,
        *,
        ready_time=None,
        input_cutoff=None,
        input_start=None,
        intended_text=None,
        spans=None,
        metadata=None,
        end_of_turn=False,
    ):
        x = np.asarray(wave, np.float32).reshape(-1)
        assert np.isfinite(x).all()
        if sr != OUTPUT_SR:
            g = math.gcd(sr, OUTPUT_SR)
            x = resample_poly(x, OUTPUT_SR // g, sr // g)
        ready = max(self.controller.consumed_until, float(ready_time or 0))
        cutoff = self.controller.consumed_until if input_cutoff is None else input_cutoff
        seq = len(self.records)
        voice = voiced_spans(x, OUTPUT_SR) if spans is None else spans
        output = self.controller.observe_output(
            x, voice, ready_time=ready, chunk_idx=seq, input_cutoff=cutoff
        )
        path = self.folder / "packets" / f"{seq:06d}.wav"
        sf.write(path, x, OUTPUT_SR, subtype="PCM_16")
        self.packets.append((output["playback_start"], x))
        record = dict(
            chunk_idx=seq,
            input_start=max(0, cutoff - self.block_seconds) if input_start is None else input_start,
            input_end=cutoff,
            audio_length=len(x),
            audio_file=str(path.relative_to(self.folder)),
            audio_sha256=sha(path),
            is_listen=False,
            end_of_turn=bool(end_of_turn),
            text="".join(self.unassigned_text) if intended_text is None else intended_text,
            output=output,
            metadata=metadata or {},
            wall_output_available=time.monotonic() - self.started,
        )
        self.records.append(record)
        if intended_text is None:
            self.unassigned_text = []
        with (self.folder / "chunks.jsonl").open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def continue_input(self):
        return self.controller.should_continue(self.controller.consumed_until)

    def text_turn_end(self, *, input_cutoff, reply_id, audio_complete):
        """Native LM finishes a prior partial reply without producing new audio.

        Close the grouping only; never truncate or create physical speech.
        This control sees later input, but must not grant that later knowledge
        to the already generated recording's causal input boundary.
        """
        previous = next((r for r in reversed(self.records) if r.get("audio_file")), None)
        if previous is None or previous.get("metadata", {}).get("reply_id") != reply_id:
            return
        marker = dict(
            chunk_idx=len(self.records),
            input_start=previous["input_start"],
            input_end=previous["input_end"],
            is_listen=not audio_complete,
            end_of_turn=bool(audio_complete),
            text="",
            audio_length=0,
            audio_file=None,
            native_control="text_im_end_without_new_audio",
            metadata=dict(
                reply_id=reply_id, control_input_cutoff=input_cutoff, physical_audio_unchanged=True
            ),
        )
        self.records.append(marker)
        with (self.folder / "chunks.jsonl").open("a") as f:
            f.write(json.dumps(marker, ensure_ascii=False) + "\n")

    def native_stop(self, *, at=None, evidence=None):
        at = (
            self.controller.consumed_until
            if at is None
            else max(self.controller.consumed_until, float(at))
        )
        self.controller.native_stop(at)
        kept = []
        for start, wave in self.packets:
            n = max(0, min(len(wave), round((at - start) * OUTPUT_SR)))
            if n:
                kept.append((start, wave[:n]))
        self.packets = kept
        self.unassigned_text = []
        self.native_stop_events.append(
            dict(
                at=at,
                evidence=evidence,
                origin="explicit_model_native_control; not user input trigger",
                raw_packet_files_preserved=True,
            )
        )

        marker = dict(
            chunk_idx=len(self.records),
            input_end=self.controller.consumed_until,
            input_start=self.controller.consumed_until,
            is_listen=True,
            end_of_turn=False,
            text="",
            audio_length=0,
            audio_file=None,
            native_control="STOP",
        )
        self.records.append(marker)
        with (self.folder / "chunks.jsonl").open("a") as f:
            f.write(json.dumps(marker, ensure_ascii=False) + "\n")

    def finish(self, *, complete=True, extra=None):
        if self.closed:
            return
        self.audio.close()
        self.video_frames.close()
        if self.records:
            self.records[-1]["end_of_turn"] = bool(
                (extra or {}).get("native_last_turn_complete", complete)
            )
            self.records[-1]["text"] += "".join(self.unassigned_text)
        horizon = max(
            [self.controller.consumed_until, self.controller.output_cursor]
            + [at + len(x) / OUTPUT_SR for at, x in self.packets]
        )
        track = np.zeros(math.ceil(horizon * OUTPUT_SR), np.float32)
        for at, x in self.packets:
            start = round(at * OUTPUT_SR)
            track[start : start + len(x)] += x
        sf.write(
            self.folder / "assistant_audio.wav", np.clip(track, -1, 1), OUTPUT_SR, subtype="PCM_16"
        )
        result = dict(
            schema_version="hfd_native_stream_v2",
            model=self.model,
            sample_id=self.row["sample_id"],
            task=self.row["visual_task"],
            source_video=str(self.video),
            source_video_sha256=sha(self.video),
            schedule=self.controller.ledger(),
            results=self.records,
            text_events=self.text_events,
            input_blocks=self.input_records,
            all_returned_native_speech_preserved=True,
            model_input_question_text_injected=False,
            native_stop_events=self.native_stop_events,
            clock="causal input media clock and actual output PCM playback queue",
            metrics_computed=False,
        )
        result.update(extra or {})
        atomic(self.folder / "results.json", result)
        hashes = {
            n: sha(self.folder / n)
            for n in ["results.json", "assistant_audio.wav", "dynamic_input.wav"]
        }
        for name in ("concurrency_trace.json", "roma_live_status.json"):
            if (self.folder / name).exists():
                hashes[name] = sha(self.folder / name)
        atomic(
            self.folder / "status.json",
            dict(
                state="completed" if complete else "failed",
                model=self.model,
                sample_id=self.row["sample_id"],
                output_hashes=hashes,
            ),
        )
        self.closed = True
        return result
