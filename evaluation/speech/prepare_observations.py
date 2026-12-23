"""Prepare changed native recordings without modifying previous score evidence."""

import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

from paths import BASE, WORK, ASSETS, GPU_LOCK

sys.path[:0] = [str(BASE.parent), str(BASE / "runner")]
from portable_sources import jobs, actual_row, request_epochs


def read(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def groups(records):
    current = []
    out = []
    for r in records:
        if r["is_listen"]:
            if current:
                out.append((current, False))
                current = []
            if r.get("audio_file"):
                out.append(([r], bool(r.get("end_of_turn"))))
            continue
        current.append(r)
        if r.get("end_of_turn"):
            out.append((current, True))
            current = []
    if current:
        out.append((current, False))
    return out


def prepare_one(job):
    source = Path(job["results"])
    if not source.exists():
        return "waiting"
    state = read(source.parent / "status.json")
    if state.get("state") != "completed":
        return "waiting"
    assert sha(source) == state["output_hashes"]["results.json"]
    data = read(source)
    assert data["sample_id"] == job["id"]
    audio = source.parent / "assistant_audio.wav"
    assert sha(audio) == state["output_hashes"]["assistant_audio.wav"]
    dest = WORK / "sessions" / job["model"] / job["id"]
    old = read(dest / "legacy.json") if (dest / "legacy.json").exists() else None
    if old and old["source_results_sha256"] == sha(source):
        return "cached"
    row, events, input_duration = actual_row(job, data)
    physical, sr = sf.read(audio, dtype="int16")
    assert sr == 24000 and physical.ndim == 1
    observed = max(input_duration, len(physical) / sr)
    clips = []
    for group, complete in groups(data["results"]):
        audible = [
            r
            for r in group
            if r.get("audio_file") and r["output"]["playback_end"] > r["output"]["playback_start"]
        ]
        if not audible:
            continue
        uid = f"utterance_{len(clips):03d}"
        lo = round(min(r["output"]["playback_start"] for r in audible) * sr)
        hi = min(len(physical), round(max(r["output"]["playback_end"] for r in audible) * sr))
        if hi <= lo or not np.any(physical[lo:hi]):
            continue
        clip = dest / (uid + ".wav")
        dest.mkdir(parents=True, exist_ok=True)
        sf.write(clip, physical[lo:hi], sr, subtype="PCM_16")
        chunks = [
            dict(
                chunk_idx=r["chunk_idx"],
                cutoff=r["input_end"],
                is_listen=r["is_listen"],
                playback_start=r["output"]["playback_start"],
                playback_end=r["output"]["playback_end"],
                guaranteed_zero_pcm=r["output"]["silent_packet"],
            )
            for r in audible
        ]
        clips.append(
            dict(
                utterance_id=uid,
                audio_path=str(clip),
                audio_sha256=sha(clip),
                offset=lo / sr,
                complete=complete,
                recording_observed_to_end=hi <= len(physical),
                intended_text="".join(r.get("text", "") for r in group),
                input_cutoff=group[0]["input_end"],
                input_cutoff_last=group[-1]["input_end"],
                generation_chunks=[r["chunk_idx"] for r in group],
                chunks=chunks,
            )
        )
    metadata = dict(
        **job,
        source_results=str(source),
        source_results_sha256=sha(source),
        source_audio=str(audio),
        source_audio_sha256=sha(audio),
        input_duration=input_duration,
        observed_until=observed,
        clips=clips,
        attribution_ambiguous=False,
        timing_domain="saved_actual_output_PCM_media_clock; not measured wall-clock latency",
        source_video=data["source_video"],
        source_video_sha256=data["source_video_sha256"],
        schedule=data["schedule"],
        whole_physical_audio_preserved=True,
    )
    write(dest / "row.json", row)
    (dest / "events.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events)
    )
    write(dest / "request_epochs.json", request_epochs(row, events))
    write(dest / "legacy.json", metadata)
    return "prepared"


def prepare():
    result = collections.Counter()
    selected = jobs()
    for job in selected:
        result[prepare_one(job)] += 1
    write(WORK / "prepare_status.json", dict(counts=dict(result), expected=len(selected)))
    print(
        json.dumps(dict(stage="prepare", counts=dict(result), expected=len(selected))), flush=True
    )


def asr():
    import fcntl
    from hfd_bench.detectors.speech import WhisperASR, detect_utterance

    lock = GPU_LOCK.open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read(ASSETS / "configs/vad_calibration.json")
    backend = WhisperASR(ASSETS / "vendor/models/whisper-large-v3", "cuda:0")
    counters = collections.Counter()
    errors = []
    for job in jobs():
        folder = WORK / "sessions" / job["model"] / job["id"]
        if not (folder / "legacy.json").exists():
            raise ValueError("Missing prepared source: " + str(folder))
        legacy = read(folder / "legacy.json")
        target = folder / "detections_asr.json"
        if target.exists():
            existing = read(target)
            if existing.get("source_results_sha256") == legacy["source_results_sha256"]:
                counters["cached_sessions"] += 1
                continue
        segments = []
        for clip in legacy["clips"]:
            try:
                d = detect_utterance(
                    clip["audio_path"],
                    job["language"],
                    backend,
                    config,
                    offset=clip["offset"],
                    utterance_id=clip["utterance_id"],
                    intended_text=clip["intended_text"],
                )
                if d is None:
                    continue
                d.update(
                    complete=clip["complete"],
                    audio_present=True,
                    input_cutoff=clip["input_cutoff"],
                    input_cutoff_last=clip["input_cutoff_last"],
                    generation_chunks=clip["generation_chunks"],
                    parent_utterance_id=clip["utterance_id"],
                )
                segments.append(d)
                counters["utterances"] += 1
            except Exception as e:
                errors.append(
                    dict(
                        model=job["model"],
                        id=job["id"],
                        utterance=clip["utterance_id"],
                        error=repr(e),
                    )
                )
                raise
        write(
            target,
            dict(
                source_results_sha256=legacy["source_results_sha256"],
                speech_segments=segments,
                failures=[],
                asr=backend.identity,
                actual_audio_not_generation_text=True,
            ),
        )
        counters["new_sessions"] += 1
        if counters["new_sessions"] % 10 == 0:
            write(
                WORK / "asr_status.json",
                dict(state="running", counts=dict(counters), errors=errors),
            )
            print(json.dumps(dict(stage="asr", counts=dict(counters))), flush=True)
    write(WORK / "asr_status.json", dict(state="complete", counts=dict(counters), errors=errors))


def utmos():
    import fcntl
    from hfd_bench.detectors.utmos import UTMOSv2

    lock = GPU_LOCK.open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    backend = UTMOSv2(ASSETS, "cuda:0")
    done = 0
    failed = []
    for job in jobs():
        folder = WORK / "sessions" / job["model"] / job["id"]
        p = folder / "detections_asr.json"
        d = read(p)
        for s in d["speech_segments"]:
            if not s["complete"] or s.get("utmosv2"):
                continue
            try:
                s["utmosv2"] = backend.score(s["audio_path"])
                done += 1
                s.pop("utmosv2_na_reason", None)
            except Exception as e:
                s["utmosv2_na_reason"] = type(e).__name__ + ":" + str(e)
                failed.append(
                    dict(
                        model=job["model"],
                        id=job["id"],
                        utterance_id=s["utterance_id"],
                        audio_sha256=s["audio_sha256"],
                        reason=s["utmosv2_na_reason"],
                    )
                )
        write(p, d)
        if done and done % 10 == 0:
            write(WORK / "utmos_status.json", dict(state="running", scored=done, failed=failed))
    write(
        WORK / "utmos_status.json",
        dict(
            state="complete" if not failed else "partial",
            scored=done,
            failed=failed,
            identity=backend.identity,
        ),
    )


if __name__ == "__main__":
    gate = WORK / "evaluation_start_gate.json"
    if gate.exists() and read(gate).get("allow_start") is False:
        raise SystemExit(
            "Evaluation is paused by the user; no preparation or scoring stage will start"
        )
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "asr", "utmos"])
    a = p.parse_args()
    globals()[a.stage]()
