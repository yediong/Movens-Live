"""Versioned unknown recovery using immutable archives; original outputs untouched."""

from pathlib import Path
import os
import json
import copy
import tarfile
import tempfile
import shutil
import argparse
import time
import subprocess
import numpy as np
import pipeline as p
from batch_store import atomic, sha
from recovery_segments import partial_rows, subtract, clip_segments, merge_segments

C = Path(__file__).resolve().parent
W = Path(p.h.CONFIG["work"])
ROOT = W / "recovery_v2"
REVISION = "partial_timeline_recovery_v2"


def unknown(a, b, error):
    return dict(
        start=a,
        end=b,
        kind="unknown",
        role_uncertain=True,
        reason="technical_or_invalid_segmentation",
        error=error,
    )


def archive_json(tf, name):
    try:
        return json.load(tf.extractfile(name))
    except KeyError:
        return None


def extract(tf, name, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tf.extractfile(name) as src, dest.open("wb") as out:
        shutil.copyfileobj(src, out)
    return dest


def windows(hybrid):
    needs = p.h.rules.merge_spans(
        [[x["start"], x["end"]] for x in hybrid["unknown"]]
        + [[x["start"], x["end"]] for x in hybrid["segments"] if x.get("role_uncertain")]
    )
    result = []
    for a, b in needs:
        lo = a
        while lo < b - 1e-7:
            hi = min(b, lo + 10.0)
            offset = max(0.0, lo - 1.0)
            end = min(hybrid["video"]["video_duration"], hi + 1.0)
            result.append((lo, hi, offset, round((end - offset) * 10) / 10))
            lo = hi
    return result


class Context:
    def __init__(self, tf, model, s, hybrid, scratch, scales):
        self.s = s
        self.sid = s["id"]
        self.hybrid = hybrid
        f = extract(tf, f"{model}/sessions/{self.sid}/features.npz", scratch / "features.npz")
        self.features = p.h.rules.load_features_fast(f)
        self.pos = p.h.rules.positions(self.features, scales)
        self.refs = {
            t["task_id"]: p.h.rules.positions(
                p.h.cap(p.h.reference(t["native_feature_path"]), t["duration"]), scales
            )
            for t in s["turns"]
        }

    def classify(self, rows, offset, lo, hi, key):
        segments = []
        decisions = []
        issues = []
        for a, b, kind, label, role in rows:
            a = max(lo, a + offset)
            b = min(hi, b + offset)
            if b <= a:
                continue
            scores = {}
            identity = None
            if kind == "motion":
                ix = (self.features["times"] < b) & (self.features["until"] > a)
                n = int(ix.sum())
                invalid = [
                    k
                    for k, ref in self.refs.items()
                    if any(len(ref[g]) < 2 for g in p.h.rules.GROUPS)
                ]
                if n < 2 or invalid:
                    issues.append(
                        unknown(
                            a,
                            b,
                            f"Insufficient motion samples: query={n}; invalid_references={invalid}",
                        )
                    )
                    continue
                for k, ref in self.refs.items():
                    scores[k] = float(
                        np.sqrt(
                            np.mean(
                                [
                                    np.mean(
                                        (self.pos[g][ix] - p.h.rules.resample_profile(ref[g], n))
                                        ** 2
                                    )
                                    for g in p.h.rules.GROUPS
                                ]
                            )
                        )
                    )
                if not scores or not all(np.isfinite(list(scores.values()))):
                    issues.append(unknown(a, b, "Invalid similarity scores"))
                    continue
                winner = min(scores, key=scores.get)
                identity = (
                    next(
                        "motion:" + self.sid + ":turn" + str(t["turn_index"])
                        for t in self.s["turns"]
                        if t["task_id"] == winner
                    )
                    if scores[winner] <= 0.5
                    else "other:" + self.sid + ":" + label.strip().lower()
                )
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
                utterance_id=key + ":" + str(a),
                recovery_revision=REVISION,
            )
            segments.append(seg)
            decisions.append(
                dict(segment=seg, scores=scores, threshold=0.5, threshold_calibrated=False)
            )
        covered = [(s["start"], s["end"]) for s in segments + issues]
        issues.extend(
            unknown(a, b, "Missing explicit timeline coverage")
            for a, b in subtract(lo, hi, covered)
        )
        return segments, decisions, issues


def recover_session(tf, model, s, mode, scales):
    sid = s["id"]
    base = W / model / "sessions" / sid
    original = json.loads((base / "forced.json").read_text())
    hybrid = json.loads((base / "hybrid.json").read_text())
    prior = ROOT / "offline" / model / "sessions" / sid / "forced.json"
    source = json.loads(prior.read_text()) if mode == "final" and prior.exists() else original
    output = copy.deepcopy(source)
    output.update(
        recovery_revision=REVISION,
        recovery_mode=mode,
        original_unknown_seconds=sum(x["end"] - x["start"] for x in original["technical_unknown"]),
    )
    if not source["technical_unknown"]:
        return output
    out = ROOT / mode / model / "sessions" / sid
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hfd-recovery-", dir=ROOT) as td:
        scratch = Path(td)
        ctx = Context(tf, model, s, hybrid, scratch, scales)
        errors = []
        add = []
        decisions = []
        audit = []
        if mode == "offline":
            win = windows(hybrid)
            for old in source["technical_unknown"]:
                lo, hi = old["start"], old["end"]
                candidates = []
                for i, (a, b, offset, duration) in enumerate(win):
                    if abs(a - lo) > 1e-6 or abs(b - hi) > 1e-6:
                        continue
                    key = f"{sid}__unknown_{i:03d}"
                    for folder in ("force_qwen", "force_qwen/repair"):
                        name = f"{model}/sessions/{sid}/{folder}/results/Qwen3.5-4B/{key}.json"
                        raw = archive_json(tf, name)
                        if raw is None:
                            continue
                        try:
                            rows, parser = partial_rows(raw, duration, p.parse_segments)
                            seg, dec, err = ctx.classify(rows, offset, lo, hi, key)
                            candidates.append(
                                (
                                    sum(e["end"] - e["start"] for e in err),
                                    seg,
                                    dec,
                                    err,
                                    dict(raw_member=name, parser=parser),
                                )
                            )
                        except (ValueError, TypeError, KeyError) as e:
                            audit.append(dict(raw_member=name, error=str(e)))
                if candidates:
                    _, seg, dec, err, proof = min(candidates, key=lambda x: x[0])
                    add += seg
                    decisions += dec
                    errors += err
                    audit.append(proof)
                else:
                    errors.append(copy.deepcopy(old))
        else:
            video = None
            for i, old in enumerate(source["technical_unknown"]):
                lo, hi = old["start"], old["end"]

                if old.get("error", "").startswith("Insufficient motion samples:"):
                    errors.append(copy.deepcopy(old))
                    continue
                if video is None:
                    video = extract(tf, f"{model}/videos/{sid}/motion.mp4", scratch / "motion.mp4")
                offset = max(0.0, lo - 1.0)
                end = min(hybrid["video"]["video_duration"], hi + 1.0)
                import imageio_ffmpeg

                clip = scratch / f"gap-{i:03d}.mp4"
                subprocess.run(
                    [
                        imageio_ffmpeg.get_ffmpeg_exe(),
                        "-v",
                        "error",
                        "-y",
                        "-ss",
                        str(offset),
                        "-i",
                        str(video),
                        "-t",
                        str(end - offset),
                        "-an",
                        "-c:v",
                        "libx264",
                        "-threads",
                        "1",
                        str(clip),
                    ],
                    check=True,
                )
                duration = round((end - offset) * 10) / 10
                key = f"{sid}__recovery_{i:03d}"
                work = scratch / f"query-{i:03d}"
                prompt = (
                    p.PROMPT
                    + f"\nClip duration: {duration:.2f} seconds. Include stationary time. The last interval must end at {duration:.2f}. Return five fields for every interval."
                )
                req = p.request(key, clip, prompt, duration)
                p.run_qwen(work, [req])
                raw = json.loads((work / "results/Qwen3.5-4B" / (key + ".json")).read_text())
                atomic(
                    out / (key + ".json"),
                    dict(offset=offset, target=[lo, hi], request=req, raw=raw),
                )
                try:
                    rows, parser = partial_rows(raw, duration, p.parse_segments)
                    seg, dec, err = ctx.classify(rows, offset, lo, hi, key)
                    add += seg
                    decisions += dec
                    errors += err
                    audit.append(dict(query=key, parser=parser))
                except (ValueError, TypeError, KeyError) as e:
                    errors.append(unknown(lo, hi, str(e)))
        removed = [(e["start"], e["end"]) for e in source["technical_unknown"]]
        output["segments"] = merge_segments(
            clip_segments(source["segments"], removed) + add,
            hybrid["source_fps"],
            hybrid["source_frames"],
        )
        output["technical_unknown"] = errors
        output["recovery_decisions"] = decisions
        output["recovery_audit"] = audit
        old_seconds = sum(b - a for a, b in removed)
        new_seconds = sum(e["end"] - e["start"] for e in errors)
        assert new_seconds <= old_seconds + 1e-6
        for e in errors:
            assert not any(
                min(e["end"], s["end"]) - max(e["start"], s["start"]) > 1e-7
                for s in output["segments"]
            ), "Known/unknown overlap"
        return output


def score(model, mode, sessions):
    out = ROOT / mode / model
    events = {}
    rows = []
    before = after = total = 0.0
    affected = 0
    errors = 0
    for e in p.h.lines(p.h.D / "events.jsonl"):
        if e["branch"] == "motion":
            events.setdefault(e["manifest_id"], []).append(e)
    clusters = p.h.cluster_sources(sessions)
    for s in sessions:
        sid = s["id"]
        v = json.loads((out / "sessions" / sid / "forced.json").read_text())
        h = json.loads((W / model / "sessions" / sid / "hybrid.json").read_text())
        before += v["original_unknown_seconds"]
        after += sum(x["end"] - x["start"] for x in v["technical_unknown"])
        total += h["duration"]
        affected += bool(v["technical_unknown"])
        errors += len(v["technical_unknown"])
        import motion_third_party as policy

        segments = v["segments"] + v["technical_unknown"]
        scored = p.h.score_session(
            dict(s, duration=h["duration"]), events[sid], segments, clusters[sid]
        )
        lookup = {e["event_id"]: e for e in events[sid]}
        observation = dict(
            attempted=True, supported=True, observed_until=h["duration"], segments=segments
        )
        rows.extend(
            policy.apply(lookup[r["event_id"]], observation, r, events[sid])
            if r["task"] == "third-party"
            else r
            for r in scored
        )
    p.h.export_summary(
        out / "scores", rows, p.SOURCES[model][0] + " " + REVISION + " " + mode, 2000
    )
    summary = dict(
        model=model,
        mode=mode,
        revision=REVISION,
        sessions=len(sessions),
        original_unknown_seconds=before,
        remaining_unknown_seconds=after,
        unknown_percent=100 * after / total,
        sessions_with_unknown=affected,
        unknown_segments=errors,
        updated=time.time(),
    )
    atomic(out / "summary.json", summary)
    dest = Path(p.h.CONFIG["archives"]) / "recovery_v2" / mode
    dest.mkdir(parents=True, exist_ok=True)
    temp = ROOT / f"{mode}-{model}.tar"
    with tarfile.open(temp, "w") as tf:
        tf.add(out, arcname=model)
    target = dest / (model + ".tar")
    upload = target.with_suffix(".tar.partial")
    shutil.copyfile(temp, upload)
    assert sha(upload) == sha(temp)
    os.replace(upload, target)
    temp.unlink()
    atomic(dest / (model + ".json"), summary)
    print("SCORED", json.dumps(summary), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["offline", "final"], default="offline")
    ap.add_argument("--models", default="hfd")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    ROOT.mkdir(exist_ok=True)
    sessions = p.h.lines(p.h.ROOT / "gt_inputs.jsonl")
    by_id = {s["id"]: s for s in sessions}
    scales = p.h.rules.prepare_scales(p.read(p.h.FROZEN / "dependencies/scales.json"))
    import torch

    torch.set_num_threads(1)
    count = 0
    status = ROOT / f"status_{args.mode}_gpu{os.environ.get('HFD_GPU_ID', '0')}.json"
    for model in args.models.split(","):
        for idx in sorted((Path(p.h.CONFIG["archives"]) / model).glob("batch-*.json")):
            meta = json.loads(idx.read_text())
            missing = [
                sid
                for sid in meta["sessions"]
                if not (ROOT / args.mode / model / "sessions" / sid / "forced.json").exists()
            ]
            if not missing:
                continue
            with tarfile.open(idx.with_suffix(".tar")) as tf:
                for sid in missing:
                    output = recover_session(tf, model, by_id[sid], args.mode, scales)
                    atomic(ROOT / args.mode / model / "sessions" / sid / "forced.json", output)
                    count += 1
                    atomic(
                        status,
                        dict(
                            stage="running",
                            pid=os.getpid(),
                            model=model,
                            session=sid,
                            processed_this_run=count,
                            updated=time.time(),
                        ),
                    )
                    if output["original_unknown_seconds"]:
                        print(
                            "RECOVER",
                            model,
                            sid,
                            output["original_unknown_seconds"],
                            sum(e["end"] - e["start"] for e in output["technical_unknown"]),
                            flush=True,
                        )
                    if args.limit and count >= args.limit:
                        return
        complete = all(
            (ROOT / args.mode / model / "sessions" / s["id"] / "forced.json").exists()
            for s in sessions
        )
        if complete:
            score(model, args.mode, sessions)
    if p._RESIDENT is not None:
        p._RESIDENT.close()
    atomic(
        status,
        dict(stage="complete_available_archives", processed_this_run=count, updated=time.time()),
    )


if __name__ == "__main__":
    main()
