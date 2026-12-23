"""Recognize generated motion and score the resulting interaction timeline."""

from pathlib import Path
import sys
import os
import json
import time
import copy
import subprocess
import math
import adapter as h
import numpy as np

CODE = Path(__file__).resolve().parent
R = Path(h.CONFIG["work"])
R.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(h.PACKAGE))
from hfd_bench.motion_io import resample_qpos
from joints import NATIVE_JOINT_NAMES

SOURCES = {"hfd": (h.CONFIG["model_name"], Path(h.CONFIG["predictions"]))}
write = h.write
read = h.read
_RESIDENT = None


def qwen_call(work):
    global _RESIDENT

    if _RESIDENT is None:
        from resident_client import Resident

        _RESIDENT = Resident(CODE, R)
    return _RESIDENT.call(work)


from hfd_bench.motion_detection import fallback
from hfd_bench.motion_detection.vlm_render import render_generated


def state(**kw):
    gpu = os.environ.get("HFD_GPU_ID", "0")
    value = dict(pid=os.getpid(), updated=time.time(), workspace=str(R), gpu=int(gpu), **kw)
    write(R / ("status_gpu" + gpu + ".json"), value)

    if gpu == "0":
        write(R / "status.json", value)


def initialize():
    import torch

    torch.set_num_threads(1)
    kin = h.rules.frozen_kinematics()
    assert list(NATIVE_JOINT_NAMES) == kin.joints, "Native prediction joint order mismatch"
    scales = h.rules.prepare_scales(read(h.FROZEN / "dependencies/scales.json"))
    with np.load(h.FROZEN / "dependencies/listen_bank.npz") as z:
        bank = z["joints"]
    return kin, scales, bank


def recognize(model, s, kin, scales, bank):
    out = R / model
    sid = s["id"]
    folder = SOURCES[model][1] / "sessions" / sid
    p = folder / "prediction_qpos.npz"
    done = out / "sessions" / sid / "rules.json"
    digest = h.sha(p)
    if done.exists():
        old = read(done)
        assert old["input_sha256"] == digest
        return old
    receipt = read(folder / "complete.json")
    assert receipt["full_stream"]
    proof = (
        read(folder / "retarget_complete.json")["output_sha256"]
        if receipt["human"]
        else receipt["prediction_sha256"]
    )
    assert digest == proof, "Prediction checksum mismatch"
    with np.load(p, allow_pickle=False) as z:
        q = z["qpos_36"]
        fps = float(z["fps"])
        assert str(z["layout"]) == "xyz_wxyz_native29"
    duration = len(q) / fps
    times = np.arange(int(np.ceil(duration * 50 - 1e-8))) / 50
    q50 = resample_qpos(q, fps, np.minimum(times, (len(q) - 1) / fps))
    trace = h.pre.measured_trace(
        times,
        np.minimum(times + 0.02, duration),
        q50,
        "reference",
        duration,
        provenance=dict(
            kind="generated_baseline",
            input=str(p),
            input_sha256=digest,
            source_fps=fps,
            resample="existing linear translation/joints and quaternion SLERP, endpoint hold",
            robot_execution_measured=False,
        ),
    )
    features = kin.features(trace)
    fp = out / "sessions" / sid / "features.npz"
    h.pre.save_features(fp, features)
    templates = {
        t["task_id"]: h.cap(h.reference(t["native_feature_path"]), t["duration"])
        for t in s["turns"]
    }
    evidence = (
        h.rules.positions(features, scales),
        h.rules.neutral_distances(features, scales, bank),
    )
    caches = {}
    pred = {}
    routing = {}
    for t in s["turns"]:
        k = sid + "__" + t["task_id"]
        v = h.rules.build_matches(
            features,
            templates[t["task_id"]],
            scales,
            bank,
            [f for tk, f in templates.items() if tk != t["task_id"]],
            speed_factors=(0.9, 1.0, 1.1),
            scan_stride=0.2,
            query_evidence=evidence,
        )
        caches[k] = dict(
            v, times=times.tolist(), until=trace.until.tolist(), GT_times_used=False, query_id=k
        )
        h.rules.write_cache(out / "cache" / (k + ".npz"), caches[k])
        pred[k], routing[k] = h.fixed_rule(caches[k])
    resolved, paths, diagnostics = h.resolve_session(pred, caches)
    clocked = dict(s, duration=duration)
    segments, instances = h.task_instances(clocked, resolved, paths)
    unknown, uncertainty = h.uncertainty_from_caches(clocked, segments, caches, paths)
    result = dict(
        id=sid,
        input_sha256=digest,
        predictions=pred,
        routing=routing,
        segments=segments,
        unknown=unknown,
        instances=instances,
        uncertainty=uncertainty,
        source_fps=fps,
        source_frames=len(q),
        duration=duration,
        reference_features=str(fp),
        diagnostics=diagnostics,
    )
    write(done, result)
    return result


def request(key, video, prompt, duration, **extra):
    n = h.core.frame_budget(duration, 5.0)
    return dict(
        query_id=key,
        video=str(video),
        prompt=prompt,
        sampled_video_fps=5.0,
        sampling_nframes=n,
        max_frames=n,
        max_pixels=384 * 384,
        video_duration_seconds=duration,
        **extra,
    )


def run_qwen(work, requests):
    work.mkdir(parents=True, exist_ok=True)
    h.writelines(work / "requests.jsonl", requests)
    write(work / "experiment_config.json", dict(aggregate_before_scoring=True))
    for name in ("model-plan-0.json", "model-sources.json", "gpu-access.json"):
        write(work / name, read(h.WORK / name))
    if not requests:
        return
    existing = [work / "results/Qwen3.5-4B" / (r["query_id"] + ".json") for r in requests]
    if all(
        p.exists() and read(p).get("status") == "ok" and read(p).get("request") == r
        for p, r in zip(existing, requests)
    ):
        return
    qwen_call(work)

    failures = [
        r
        for r in requests
        if read(work / "results/Qwen3.5-4B" / (r["query_id"] + ".json"))["status"] != "ok"
    ]
    if failures:
        qwen_call(work)


def hybrid(model, s, result):
    out = R / model
    sid = s["id"]
    done = out / "sessions" / sid / "hybrid.json"
    if done.exists():
        return read(done)
    pending = [t for t in s["turns"] if not result["predictions"][sid + "__" + t["task_id"]]]
    unknown = result["unknown"]
    video = None
    if pending or unknown or any(x.get("role_uncertain") for x in result["segments"]):
        video = render_generated(
            h.B, dict(s, reference_features=result["reference_features"]), out / "videos" / sid, 10
        )
    requests = [
        request(
            sid + "__" + t["task_id"],
            video["video"],
            h.props.props_prompt(t["caption"]),
            video["video_duration"],
            query=t["caption"],
        )
        for t in pending
    ]
    work = out / "sessions" / sid / "original_qwen"
    run_qwen(work, requests)
    caches = {
        sid + "__" + t["task_id"]: h.rules.read_cache(
            out / "cache" / (sid + "__" + t["task_id"] + ".npz")
        )
        for t in s["turns"]
    }
    pred = copy.deepcopy(result["predictions"])
    errors = []
    selected = read(h.FROZEN / "dependencies/listen_selected.json")
    method = next(m for m in selected["methods"] if m["name"] == selected["method"])
    with np.load(h.FROZEN / "dependencies/listen_bank.npz") as z:
        bank = z["joints"]
    feat = None

    for t, r in zip(pending, requests):
        key = r["query_id"]
        raw = read(work / "results/Qwen3.5-4B" / (key + ".json"))
        try:
            try:
                val = fallback.response_intervals(raw, result["duration"])
            except Exception:
                repair = dict(
                    r,
                    prompt=r["prompt"]
                    + "\nReturn ONLY a JSON array of [start_seconds,end_seconds] pairs; [] if absent. No explanation.",
                )
                retry = out / "sessions" / sid / "original_qwen_repair"
                run_qwen(retry, [repair])
                raw = read(retry / "results/Qwen3.5-4B" / (key + ".json"))
                val = fallback.response_intervals(raw, result["duration"])
            if method.get("tau") is not None and (
                not method.get("later_only") or t["turn_index"] > 0
            ):
                if feat is None:
                    feat = h.listen.feature_one(
                        dict(s, reference_features=result["reference_features"]), work, bank
                    )
                val, _ = h.listen.guard(
                    val,
                    feat,
                    method["tau"],
                    method["hold"],
                    method["lookahead"],
                    method["speed_limit"],
                    method.get("approach", False),
                )
            pred[key] = val
        except Exception as e:
            errors.append(dict(query_id=key, error=str(e)))
    resolved, paths, diag = h.resolve_session(pred, caches)
    segments, instances = h.task_instances(dict(s, duration=result["duration"]), resolved, paths)
    unknown, uncertainty = h.uncertainty_from_caches(
        dict(s, duration=result["duration"]), segments, caches, paths
    )
    value = dict(
        result,
        segments=segments,
        unknown=unknown,
        instances=instances,
        uncertainty=uncertainty,
        video=video,
        original_qwen_errors=errors,
        final_predictions=resolved,
    )
    write(done, value)
    return value


PROMPT = """Analyze ONLY the visible robot motion in this video. Ignore whether it follows an instruction. Split the ENTIRE clip into consecutive intervals of a single action intent, including stationary intervals. Different actions, stopping, resuming, and restarting are meaningful boundaries; normal cyclic steps of the same action are not. An incorrect/unrelated action is still an action. Choose your best interpretation; do not output unknown. For each interval return [start_seconds,end_seconds,"motion" or "still","short actual action description","new" or "continue" or "restart"]. Times are relative to THIS clip, start at 0, cover the clip without gaps or overlaps. Return ONLY a JSON array. Be concise. Do not infer target-action identity from an expected schedule."""


def parse_segments(raw, duration):
    if raw.get("status") != "ok":
        raise ValueError(raw.get("reason", "inference failed"))
    text = raw["response"].strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        remaining = text.strip()
        rows = []
        while remaining:
            row, end = decoder.raw_decode(remaining)
            if not isinstance(row, (list, dict)):
                raise ValueError("Non-interval JSON value")
            rows.append(row)
            remaining = remaining[end:]
            if remaining and not (remaining[0].isspace() or remaining[0] == ","):
                raise ValueError("Invalid JSON interval separator")
            remaining = remaining.lstrip()
            if remaining.startswith(","):
                remaining = remaining[1:].lstrip()
                if not remaining:
                    raise ValueError("Trailing separator")
    if isinstance(rows, list) and len(rows) == 5 and isinstance(rows[0], (int, float)):
        rows = [rows]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Empty segmentation")
    end = 0.0
    ans = []
    for row in rows:
        if isinstance(row, dict):
            m = row.get("motion", row.get("kind"))
            role = row.get("role", m if m in ("new", "continue", "restart") else "new")
            kind = "motion" if m in ("new", "continue", "restart", "motion") else m
            row = [
                row.get("start_seconds", row.get("start")),
                row.get("end_seconds", row.get("end")),
                kind,
                row.get("description", ""),
                role,
            ]
        if not isinstance(row, list):
            raise ValueError("Expected interval array or object")
        if len(row) == 4 and row[2] == "still":
            row = [*row, "new"]
        if len(row) != 5:
            raise ValueError("Expected five fields")
        if not isinstance(row[3], str) or not row[3].strip():
            raise ValueError("Missing action description")
        a, b = float(row[0]), float(row[1])
        if (
            not math.isfinite(a + b)
            or b <= a
            or b > duration + 0.4
            or abs(a - end) > 0.3
            or row[2] not in ("motion", "still")
            or row[4] not in ("new", "continue", "restart")
        ):
            raise ValueError("Invalid segmentation timeline")
        a = end
        b = min(duration, b)
        if b <= a:
            raise ValueError("Outside video")
        ans.append([a, b, *row[2:]])
        end = b
    if abs(end - duration) > 0.4:
        raise ValueError("Incomplete timeline")
    ans[-1][1] = duration
    return ans


def forced(model, s, result, scales):
    out = R / model
    sid = s["id"]
    done = out / "sessions" / sid / "forced.json"
    if done.exists():
        return read(done)
    needs = h.rules.merge_spans(
        [[x["start"], x["end"]] for x in result["unknown"]]
        + [[x["start"], x["end"]] for x in result["segments"] if x.get("role_uncertain")]
    )
    if not needs:
        value = dict(
            segments=result["segments"], technical_unknown=[], decisions=[], forced_seconds=0
        )
        write(done, value)
        return value
    video = result.get("video") or render_generated(
        h.B, dict(s, reference_features=result["reference_features"]), out / "videos" / sid, 10
    )
    features = h.rules.load_features_fast(result["reference_features"])
    pos = h.rules.positions(features, scales)
    refs = {
        t["task_id"]: h.rules.positions(
            h.cap(h.reference(t["native_feature_path"]), t["duration"]), scales
        )
        for t in s["turns"]
    }
    work = out / "sessions" / sid / "force_qwen"
    requests = []
    windows = []
    import imageio_ffmpeg

    for a, b in needs:
        lo = a
        while lo < b - 1e-7:
            hi = min(b, lo + 10.0)
            start = max(0.0, lo - 1.0)
            end = min(video["video_duration"], hi + 1.0)
            key = f"{sid}__unknown_{len(windows):03d}"
            clip = work / (key + ".mp4")
            clip.parent.mkdir(parents=True, exist_ok=True)
            if not clip.exists():
                subprocess.run(
                    [
                        imageio_ffmpeg.get_ffmpeg_exe(),
                        "-v",
                        "error",
                        "-y",
                        "-ss",
                        str(start),
                        "-i",
                        video["video"],
                        "-t",
                        str(end - start),
                        "-an",
                        "-c:v",
                        "libx264",
                        "-threads",
                        "1",
                        str(clip),
                    ],
                    check=True,
                )
            duration = round((end - start) * 10) / 10
            requests.append(
                request(key, clip, PROMPT + f"\nClip duration: {duration:.2f} seconds.", duration)
            )
            windows.append((lo, hi, start, duration))
            lo = hi
    run_qwen(work, requests)
    segments = copy.deepcopy([x for x in result["segments"] if not x.get("role_uncertain")])
    decisions = []
    errors = []
    for req, (lo, hi, offset, duration) in zip(requests, windows):
        raw = read(work / "results/Qwen3.5-4B" / (req["query_id"] + ".json"))
        try:
            try:
                rows = parse_segments(raw, duration)
            except Exception:
                retry = work / "repair"
                rr = dict(
                    req,
                    prompt=req["prompt"]
                    + '\nRequired example format: [[0,2,"still","standing","new"],[2,5,"motion","walking","new"]]. Cover the actual clip duration.',
                )
                run_qwen(retry, [rr])
                rows = parse_segments(
                    read(retry / "results/Qwen3.5-4B" / (req["query_id"] + ".json")), duration
                )
            for a, b, kind, label, role in rows:
                a = max(lo, a + offset)
                b = min(hi, b + offset)
                if b <= a:
                    continue
                scores = {}
                identity = None
                if kind == "motion":
                    ix = (features["times"] < b) & (features["until"] > a)
                    for key, ref in refs.items():
                        scores[key] = float(
                            np.sqrt(
                                np.mean(
                                    [
                                        np.mean(
                                            (
                                                pos[g][ix]
                                                - h.rules.resample_profile(ref[g], int(ix.sum()))
                                            )
                                            ** 2
                                        )
                                        for g in h.rules.GROUPS
                                    ]
                                )
                            )
                        )
                    winner = min(scores, key=scores.get)
                    if scores[winner] <= 0.5:
                        identity = next(
                            "motion:" + sid + ":turn" + str(t["turn_index"])
                            for t in s["turns"]
                            if t["task_id"] == winner
                        )
                    else:
                        identity = "other:" + sid + ":" + label.strip().lower()
                seg = dict(
                    start=a,
                    end=b,
                    kind="silence" if kind == "still" else "task",
                    intent_id=identity,
                    intent_resolved=True,
                    role_uncertain=False,
                    role="continuation"
                    if role == "continue"
                    else ("restart" if role == "restart" else "new_task"),
                    description=label,
                    forced=True,
                    confidence="uncalibrated",
                    source="qwen_boundary_then_vector_similarity",
                    utterance_id=req["query_id"] + ":" + str(a),
                    source_start_frame=int(np.floor(a * result["source_fps"])),
                    source_end_frame_exclusive=int(np.ceil(b * result["source_fps"])),
                )
                segments.append(seg)
                decisions.append(
                    dict(segment=seg, scores=scores, threshold=0.5, threshold_calibrated=False)
                )
        except Exception as e:
            errors.append(
                dict(
                    start=lo,
                    end=hi,
                    kind="unknown",
                    role_uncertain=True,
                    reason="technical_or_invalid_segmentation",
                    error=str(e),
                )
            )

    merged = []
    for seg in sorted(segments, key=lambda x: (x["start"], x["end"])):
        if (
            merged
            and seg["start"] <= merged[-1]["end"] + 0.04
            and seg["kind"] == merged[-1]["kind"]
            and seg.get("intent_id") == merged[-1].get("intent_id")
            and seg.get("role") != "restart"
        ):
            merged[-1]["end"] = max(merged[-1]["end"], seg["end"])
            merged[-1]["includes_forced"] = True
        else:
            merged.append(seg)
    for seg in merged:
        seg.update(
            source_start_frame=int(np.floor(seg["start"] * result["source_fps"])),
            source_end_frame_exclusive=min(
                result["source_frames"], int(np.ceil(seg["end"] * result["source_fps"]))
            ),
        )
    value = dict(
        parser_revision="json_stream_v2",
        segments=merged,
        technical_unknown=errors,
        decisions=decisions,
        forced_seconds=sum(b - a for a, b in needs),
    )
    write(done, value)
    return value


def score(model, sessions):
    events = {}
    for e in h.lines(h.D / "events.jsonl"):
        if e["branch"] == "motion":
            events.setdefault(e["manifest_id"], []).append(e)
    clusters = h.cluster_sources(sessions)
    counts = {}
    out = R / model
    for mode in ("original", "forced"):
        rows = []
        unknown_seconds = 0.0
        n = 0
        for s in sessions:
            p = out / "sessions" / s["id"] / "hybrid.json"
            f = out / "sessions" / s["id"] / "forced.json"
            if not p.exists() or (mode == "forced" and not f.exists()):
                continue
            obs = read(p)
            n += 1
            if mode == "original":
                segments = obs["segments"] + obs["unknown"]
                unk = obs["unknown"]
            else:
                force = read(f)
                segments = force["segments"] + force["technical_unknown"]
                unk = force["technical_unknown"]
            unknown_seconds += sum(x["end"] - x["start"] for x in unk)
            rows.extend(
                h.score_session(
                    dict(s, duration=obs["duration"]), events[s["id"]], segments, clusters[s["id"]]
                )
            )
        if rows:
            h.export_summary(
                out / "scores" / mode,
                rows,
                SOURCES[model][0] + " " + mode + " (generated reference stream)",
                2000,
            )
        counts[mode] = dict(sessions=n, events=len(rows), unknown_seconds=unknown_seconds)
    write(out / "summary.json", counts)
