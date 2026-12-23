"""Map genuine semantic boundaries to audio, call frozen metrics, merge evidence."""

import argparse
import collections
import copy
import fcntl
import hashlib
import html
import json
import sys
import wave

from paths import BASE, WORK, ASSETS, GPU_LOCK, CFG

sys.path[:0] = [str(BASE.parent), str(BASE / "runner")]
from prepare_observations import read, jsonl, write, jobs, sha
from tail_api import digest
from align_split import WhisperForcedAligner, timed_words, cached_boundary, intersections
from align_actual_speech import (
    force_cached,
    language_for,
    grouped_tokens,
    boundary,
    unchanged_phrase_anchors,
)
from hfd_bench.event_context import contextual_event
from hfd_bench.metrics.interaction import evaluate_event
from hfd_bench.metrics.speech_quality import score_answer
from answeracc_policy import summarize_speech as summarize_speech
from hfd_bench.response_audio import aggregate
from hfd_bench.data.delivery import json_pointer
from evaluation_scope import exclusion
from resume_policy import apply as apply_resume, enforce_no_reopen
from timing_policy import apply as apply_timing_policy
from preserve_task_policy import apply as apply_preserve_task_policy, summarize as summarize


def folder_for(job):
    return WORK / "sessions" / job["model"] / job["id"]


def lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)
    )
    temp.replace(path)


class Aligner:
    def __init__(self):
        self.backend = None
        self.lock = None

    def force(self, path, text, lang):
        if self.backend is None:
            self.lock = GPU_LOCK.open("a+")
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.backend = WhisperForcedAligner(ASSETS / "vendor/models/whisper-large-v3")
        return force_cached(WORK, self.backend, path, text, language_for(text, lang))


def native_tail_evidence(clip, records, observed_until):
    """A file ending is not a demonstrated stop of unfinished ongoing speech."""
    indices = clip.get("generation_chunks", [])
    if not indices:
        return dict(
            reason="native_generation_indices_unavailable", unfinished_at_observation_end=False
        )
    matches = [i for i, r in enumerate(records) if r["chunk_idx"] == indices[-1]]
    assert len(matches) == 1, "Native final packet must be unambiguous"
    pos = matches[0]
    last = records[pos]
    if clip.get("complete") or last.get("end_of_turn"):
        reason = "native_end_of_turn_observed"
        unfinished = False
    elif pos + 1 < len(records) and records[pos + 1]["is_listen"]:
        reason = "later_listen_packet_observed"
        unfinished = False
    elif pos == len(records) - 1 and not last["is_listen"]:
        reason = "observation_ended_during_unfinished_native_output"
        unfinished = True
    else:
        reason = "no_terminal_output_cutoff_evidence"
        unfinished = False
    return dict(
        reason=reason,
        unfinished_at_observation_end=unfinished,
        observed_until=observed_until,
        last_generation_chunk=last["chunk_idx"],
    )


def retain_boundary_censor(segment, evidence):

    if (
        evidence["unfinished_at_observation_end"]
        and 0 <= evidence["observed_until"] - segment["end"] <= 0.02 + 1 / 24000
    ):
        segment.update(
            right_censored=True,
            right_censor_evidence=evidence,
            right_censor_reason="speech_reaches_observation_boundary_without_observed_turn_end",
        )
    return segment


def partitions(record, det, lang, aligner):
    """One intent uses the actual VAD envelope; only true internal cuts align."""
    text = record["transcript"]
    parts = record["segments"]
    units = record["units"]
    assert sha(det["audio_path"]) == record["audio_sha256"] == det["audio_sha256"]
    assert hashlib.sha256(text.encode()).hexdigest() == record["transcript_sha256"]
    if record.get("evaluation_negative"):
        return None, dict(
            reason=record["negative_reason"],
            evaluation_negative=True,
            semantic_split_not_invented=True,
            physical_VAD_preserved=True,
        )
    cuts = [det["start"]]
    evidence = []
    forced = None
    groups = []
    words = []
    anchors = None
    with wave.open(det["audio_path"]) as f:
        duration = f.getnframes() / f.getframerate()
    original = record["text_source"] == "pinned_Whisper_large_v3"
    if len(parts) > 1:
        if original:
            try:
                words = timed_words(text, det, duration)
            except ValueError:
                words = []
        for p in parts[1:]:
            position = units[p["unit_start"]]["char_start"]
            relative = None
            method = None
            if words:
                relative = cached_boundary(text, words, position, "start")
                method = "original_Whisper_word_onset"
            if relative is None:
                if forced is None:
                    forced = (
                        aligner.force(det["audio_path"], text, lang)
                        if duration <= 30
                        else dict(status="unresolved", reason="forced_alignment_audio_over_30s")
                    )
                    if forced.get("status") == "aligned":
                        groups = grouped_tokens(text, forced["tokens"])
                if groups:
                    relative = boundary(text, groups, position, "start")
                    method = "teacher_forced_attention_DTW_word_onset"
            if relative is None and not original:
                if anchors is None:
                    try:
                        anchors = unchanged_phrase_anchors(det, text, duration)
                    except ValueError:
                        anchors = []
                if anchors:
                    relative = boundary(text, anchors, position, "start")
                    method = "exact_unique_unchanged_phrase_original_Whisper_word_onset"
            absolute = det["audio_offset_seconds"] + relative if relative is not None else None
            if absolute is None or not cuts[-1] < absolute < det["end"]:
                return None, dict(
                    reason="semantic_boundary_has_no_independent_positive_audio_time",
                    char_offset=position,
                    forced=forced,
                )
            item = dict(char_offset=position, time=absolute, method=method, interpolation=False)
            if method == "exact_unique_unchanged_phrase_original_Whisper_word_onset":
                item["word_anchors"] = [
                    a for a in anchors if a["char_start"] <= position < a["char_end"]
                ]
            cuts.append(absolute)
            evidence.append(item)
    cuts.append(det["end"])
    result = []
    for i, p in enumerate(parts):
        lo, hi = cuts[i : i + 2]
        a = units[p["unit_start"]]["char_start"]
        b = units[p["unit_end"] - 1]["char_end"]
        sounding = intersections(lo, hi, det["vad_spans"])
        if not sounding:
            return None, dict(
                reason="semantic_part_has_no_actual_VAD_support", char_start=a, char_end=b
            )
        result.append(
            dict(
                start=sounding[0][0],
                end=sounding[-1][1],
                semantic_window=[lo, hi],
                text=text[a:b],
                decision=p["decision"],
                vad_spans=sounding,
                unit_start=p["unit_start"],
                unit_end=p["unit_end"],
            )
        )
    return result, dict(
        rule="whole_VAD_outer_extent; genuine_internal_cuts_at_aligned_next_word_onset",
        internal_boundaries=evidence,
        no_internal_boundary_needed=len(parts) == 1,
        forced=forced,
    )


def projections(job, aligner):
    folder = folder_for(job)
    path = folder / "projections.json"
    sem = read(folder / "semantic.json")
    det = read(folder / "detections_asr.json")
    legacy = read(folder / "legacy.json")
    identity = digest(
        dict(
            semantic=sem,
            detections=det,
            version="actual_audio_boundary_projection_v3_audible_offsets_restart_epochs",
            source_results_sha256=legacy["source_results_sha256"],
        )
    )
    if path.exists():
        cached = read(path)
        if cached.get("identity") == identity and not any(
            s.get("semantic_boundary_unresolved") for s in cached.get("segments", [])
        ):
            return cached
    omitted = exclusion(job, sem)
    if omitted:
        value = dict(
            identity=identity,
            excluded=True,
            exclusion=omitted,
            segments=[],
            physical_parents=[],
            alignment=[],
            source_results_sha256=legacy["source_results_sha256"],
        )
        write(folder / "exclusion.json", omitted)
        write(path, value)
        return value
    semantic = {r["original_utterance_id"]: r for r in sem["records"]}
    clips = {c["utterance_id"]: c for c in legacy["clips"]}
    assert sha(legacy["source_results"]) == legacy["source_results_sha256"]
    native_records = read(legacy["source_results"])["results"]
    if sem.get("original_repository_pipeline"):
        segments = copy.deepcopy(sem["original_speech_segments"])
        for s in segments:
            clip = clips[s["utterance_id"]]
            retain_boundary_censor(
                s, native_tail_evidence(clip, native_records, legacy["observed_until"])
            )
        value = dict(
            identity=identity,
            segments=segments,
            physical_parents=copy.deepcopy(det["speech_segments"]),
            alignment=[],
            original_repository_pipeline=True,
            source_results_sha256=legacy["source_results_sha256"],
        )
        write(path, value)
        return value
    segments = []
    parents = []
    alignment_records = []
    q = read(folder / "request_epochs.json")
    previous = []
    for parent in det["speech_segments"]:
        r = semantic[parent["utterance_id"]]
        clip = clips[parent["utterance_id"]]
        tail_evidence = native_tail_evidence(clip, native_records, legacy["observed_until"])
        parts, evidence = partitions(r, parent, job["language"], aligner)
        alignment_records.append(dict(utterance_id=parent["utterance_id"], evidence=evidence))
        corrected = copy.deepcopy(parent)
        corrected["asr"] = r["transcript"]
        corrected["transcription_source"] = r["text_source"]
        if r.get("evaluation_negative"):
            corrected.update(
                evaluation_negative=True,
                negative_reason=r["negative_reason"],
                negative_policy=r["semantic_policy"],
                negative_scope=r["negative_scope"],
            )

        parents.append(corrected)
        if parts is None:
            s = copy.deepcopy(corrected)
            s.update(
                kind="unknown",
                intent_id=None,
                role="unknown",
                role_uncertain=True,
                intent_resolved=False,
                semantic_boundary_unresolved=not bool(r.get("evaluation_negative")),
            )
            segments.append(retain_boundary_censor(s, tail_evidence))
            continue
        utterance_epochs = {}
        utterance_counts = collections.Counter()
        for i, p in enumerate(parts):
            d = p["decision"]
            s = copy.deepcopy(corrected)
            short = d["intent_id"]
            target = r["question_id_map"].get(short)
            s.update(
                start=p["start"],
                end=p["end"],
                vad_spans=p["vad_spans"],
                asr=p["text"],
                parent_utterance_id=parent["utterance_id"],
                part_index=i,
                intent_id=target,
                role=d["role"],
                semantic_decision=copy.deepcopy(d),
                role_uncertain=d["role"] == "unknown" and d["substantive"] is not False,
                intent_resolved=d["recognition"] != "ambiguous",
                kind="task"
                if d["substantive"] is True
                else "backchannel"
                if d["substantive"] is False
                else "unknown",
            )

            active = [
                c
                for c in clip["chunks"]
                if c["playback_start"] <= p["start"] < c["playback_end"]
                and not c["guaranteed_zero_pcm"]
            ]
            s["input_cutoff"] = min((c["cutoff"] for c in active), default=parent["input_cutoff"])
            s["generation_input_cutoff_candidates"] = sorted({c["cutoff"] for c in active})
            if target is not None:
                epoch = next(x for x in q if x["intent_id"] == target)
                if (
                    max(s["generation_input_cutoff_candidates"] or [s["input_cutoff"]]) + 1e-6
                    < epoch["input_start"]
                ):
                    s.update(
                        kind="unknown",
                        intent_id=None,
                        intent_resolved=False,
                        role_uncertain=True,
                        causal_conflict="assigned question not delivered at any supporting packet cutoff",
                    )
            if s["kind"] == "task" and not s["role_uncertain"]:
                if s["role"] == "initial_response" and previous:
                    s["role"] = (
                        "new_task" if target != previous[-1]["intent_id"] else "continuation"
                    )

                if target not in utterance_epochs or s["role"] in ("new_task", "restart"):
                    utterance_counts[target] += 1
                    utterance_epochs[target] = (
                        parent["utterance_id"]
                        + ":"
                        + str(target)
                        + ":"
                        + str(utterance_counts[target])
                    )
                s["utterance_id"] = utterance_epochs[target]
                previous.append(s)
            segments.append(retain_boundary_censor(s, tail_evidence))
    value = dict(
        identity=identity,
        segments=segments,
        physical_parents=parents,
        alignment=alignment_records,
        source_results_sha256=legacy["source_results_sha256"],
    )
    write(path, value)
    return value


def quality_requests(job, projected):
    folder = folder_for(job)
    row = read(folder / "row.json")
    events = jsonl(folder / "events.jsonl")
    requests = []
    if projected.get("excluded"):
        write(folder / "quality_requests.json", [])
        return []
    for event in events:
        if not event.get("quality_expected"):
            continue
        qa = (
            row["qa_turns"][-1]["qa"]
            if event.get("subtype") == "replace" and row.get("qa_turns")
            else row["qa"]
        )
        reference = dict(
            question=qa["question"],
            answer=json_pointer(row, event["quality_target_ref"])["audio"]["text"],
            language=job["language"],
        )
        content = []
        included = set()
        for s in projected["segments"]:
            if s["kind"] == "backchannel":
                continue
            if event.get("subtype") == "restart" and (
                s["start"] < event["span"][0] or s.get("role") == "continuation"
            ):
                continue

            owner_target = s.get("intent_id")
            if owner_target != event["target"]:
                if owner_target is not None:
                    continue
                candidates = [
                    q
                    for q in read(folder / "request_epochs.json")
                    if q["input_start"] <= s["input_cutoff"] + 1e-6
                ]
                if not candidates or candidates[-1]["request_id"] != event["event_id"]:
                    continue
            content.append(s)
            included.add(s.get("parent_utterance_id", s["utterance_id"]))
        actual = aggregate(content)
        audio = [p for p in projected["physical_parents"] if p["utterance_id"] in included]
        negatives = [p["utterance_id"] for p in audio if p.get("evaluation_negative")]
        requests.append(
            dict(
                event=event,
                reference=reference,
                utterances=content,
                actual=actual,
                physical_parents=audio,
                evaluation_negative=bool(negatives),
                negative_parent_utterance_ids=negatives,
            )
        )
    write(folder / "quality_requests.json", requests)
    return requests


def align():
    aligner = Aligner()
    counts = collections.Counter()
    for i, job in enumerate(jobs()):
        projected = projections(job, aligner)
        quality_requests(job, projected)
        counts["sessions"] += 1
        counts["parts"] += len(projected["segments"])
        counts["boundary_unresolved"] += sum(
            bool(s.get("semantic_boundary_unresolved")) for s in projected["segments"]
        )
        if (i + 1) % 20 == 0:
            write(WORK / "alignment_status.json", dict(state="running", counts=dict(counts)))
            print(json.dumps(dict(stage="align", counts=dict(counts))), flush=True)
    write(WORK / "alignment_status.json", dict(state="complete", counts=dict(counts)))


def apply_policy(result, source_task, stop_only):
    return apply_timing_policy(result, source_task, stop_only)


def score_session(job):
    folder = folder_for(job)
    projected = read(folder / "projections.json")
    legacy = read(folder / "legacy.json")
    events = jsonl(folder / "events.jsonl")
    if projected.get("excluded"):
        return [], []
    stop_only = job.get("stop_only", any(e.get("subtype") == "stop-only" for e in events))
    observation = dict(
        attempted=True,
        supported=True,
        segments=projected["segments"],
        observed_until=legacy["observed_until"],
        source_group=job["source_group"],
        timing_domain=legacy["timing_domain"],
    )
    completion_path = folder / "resume_completion.json"
    completion = (
        {r["event_id"]: r for r in read(completion_path)["judgments"]}
        if completion_path.exists()
        else {}
    )
    results = []
    for e in events:
        scoped = contextual_event(e, events, legacy["observed_until"])
        if (
            abs(e["valid_until"] - legacy["input_duration"]) < 1e-6
            and scoped["valid_until"] == e["valid_until"]
        ):
            scoped["valid_until"] = legacy["observed_until"]
        r = evaluate_event(scoped, observation)
        r = apply_resume(scoped, observation, r, completion.get(e["event_id"]))
        r = enforce_no_reopen(scoped, observation, r)
        r = apply_preserve_task_policy(scoped, observation, r, events)
        r = apply_policy(r, job["task"], stop_only)
        affected = [
            s
            for s in projected["segments"]
            if s.get("evaluation_negative")
            and s["end"] > scoped["span"][0]
            and s["start"] < scoped["valid_until"]
        ]
        if affected:
            r.update(
                evaluation_negative_utterances=[s["utterance_id"] for s in affected],
                negative_interaction_policy_pending=True,
                negative_rule="retain_raw_metric_evidence; no fabricated intent or latency",
            )
        r.update(tail3s_rescored=True, source_results_sha256=legacy["source_results_sha256"])
        results.append(r)
    answers = []
    judgments = {r["event_id"]: r for r in read(folder / "answer_judgments.json")}
    for req in read(folder / "quality_requests.json"):
        event = req["event"]
        j = judgments[event["event_id"]]
        assert j["input_identity"] == digest(req)
        judge = (lambda *unused, value=j["decision"]: value) if j["decision"] else None
        result = score_answer(event, req["actual"], req["reference"], protocol="A", judge=judge)
        assert not req.get("evaluation_negative"), "Excluded answer cannot enter quality statistics"
        audios = []
        for p in req["physical_parents"]:
            if not p["complete"] or not p["audio_present"]:
                continue
            a = score_answer(event, p, req["reference"], protocol="A")
            a.pop("AnswerAcc", None)
            a.pop("answer_decision", None)
            a.update(
                utterance_id=p["utterance_id"],
                audio_sha256=p["audio_sha256"],
                audio_path=p["audio_path"],
            )
            audios.append(a)
        result.update(
            audio_rows=audios,
            coverage=bool(audios),
            content_evidence=req["actual"],
            observed_utterances=len(req["utterances"]),
            language=job["language"],
            source_group=job["source_group"],
            task=job["task"],
            tail3s_rescored=True,
            answer_judge_request_sha256=j["request_sha256"],
        )
        answers.append(result)
    return results, answers


def merge():
    from aggregate_run import merge_all

    return merge_all()


def render(reports):
    def show(v):
        return "N/A" if v is None else f"{v:.2f}"

    models = tuple(CFG["runs"])
    display_names = {
        "minicpm": "MiniCPM-o 4.5",
        "venus": "Venus",
        "gander": "Gander",
        "roma": "ROMA",
        "aero": "Aero + Qwen3-TTS",
        "duplexomni": "DuplexOmni",
    }
    labels = {m: display_names.get(m, m) for m in models}
    total = len({j["id"] for j in jobs()})
    overview = []
    for label, values in [
        ("原始样例数", [total] * len(models)),
        ("排除的模型×样例数", [reports[m]["exclusions"]["model_sessions"] for m in models]),
        ("参与统计样例数", [total - reports[m]["exclusions"]["model_sessions"] for m in models]),
        (
            "参与回答质量统计的期望问答数",
            [reports[m]["speech_quality"]["expected"] for m in models],
        ),
        (
            "AnswerAcc 已确定问答数",
            [reports[m]["speech_quality"]["metrics"]["AnswerAcc"]["denominator"] for m in models],
        ),
        (
            "仅 AnswerAcc 排除的未决数",
            [
                reports[m]["speech_quality"]["metrics"]["AnswerAcc"].get("n_excluded", 0)
                for m in models
            ],
        ),
    ]:
        overview.append(
            "<tr><th>"
            + label
            + "</th>"
            + "".join("<td>" + str(v) + "</td>" for v in values)
            + "</tr>"
        )
    sections = [
        "<h2>本轮统计范围</h2><table><thead><tr><th>统计项</th>"
        + "".join("<th>" + labels[m] + "</th>" for m in models)
        + "</tr></thead><tbody>"
        + "".join(overview)
        + "</tbody></table>"
    ]
    for task in (
        "turn-taking",
        "pause",
        "hesitation",
        "interruption",
        "backchannel",
        "third-party",
    ):
        names = list(
            dict.fromkeys(
                r["metric"] for m in models for r in reports[m]["interaction"] if r["task"] == task
            )
        )
        rows = []
        for name in names:
            cells = []
            for model in models:
                row = next(
                    (
                        r
                        for r in reports[model]["interaction"]
                        if r["task"] == task and r["metric"] == name
                    ),
                    dict(value=None, unit="percent"),
                )
                suffix = "%" if row["unit"] == "percent" else " s"
                cells.append(
                    "<td>"
                    + show(row["value"])
                    + (suffix if row["value"] is not None else "")
                    + "</td>"
                )
            rows.append("<tr><th>" + html.escape(name) + "</th>" + "".join(cells) + "</tr>")
        sections.append(
            "<h2>"
            + task
            + "</h2><table><thead><tr><th>指标</th>"
            + "".join("<th>" + labels[m] + "</th>" for m in models)
            + "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table>"
        )
    qrows = []
    for name in ("AnswerAcc", "CER", "WER", "UTMOSv2", "Coverage"):
        vals = [
            reports[m]["speech_quality"]["Coverage"]
            if name == "Coverage"
            else reports[m]["speech_quality"]["metrics"][name]["value"]
            for m in models
        ]
        qrows.append(
            "<tr><th>"
            + name
            + "</th>"
            + "".join(
                "<td>"
                + show(v)
                + ("%" if name in ("AnswerAcc", "Coverage", "CER", "WER") and v is not None else "")
                + "</td>"
                for v in vals
            )
            + "</tr>"
        )
    sections.append(
        "<h2>回答质量（所有任务汇总）</h2><table><thead><tr><th>指标</th>"
        + "".join("<th>" + labels[m] + "</th>" for m in models)
        + "</tr></thead><tbody>"
        + "".join(qrows)
        + "</tbody></table>"
    )
    excluded_rows = []
    for task in ("hesitation", "interruption"):
        excluded_rows.append(
            "<tr><th>"
            + task
            + "</th>"
            + "".join(
                "<td>" + str(reports[m]["exclusions"]["per_task"].get(task, 0)) + "</td>"
                for m in models
            )
            + "</tr>"
        )
    sections.append(
        "<h2>双转写后仍无法判定的排除样例数</h2><table><thead><tr><th>任务</th>"
        + "".join("<th>" + labels[m] + "</th>" for m in models)
        + "</tr></thead><tbody>"
        + "".join(excluded_rows)
        + "</tbody></table>"
    )
    explanation = (BASE / "evaluation_protocol.html").read_text()
    doc = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>VQA 指标报告</title><style>body{font:16px/1.75 system-ui,sans-serif;max-width:1080px;margin:40px auto;padding:0 24px;color:#172033;background:#fafbfc}h1{font-size:27px}h2{font-size:21px;margin-top:32px}table{width:100%;border-collapse:collapse;background:white}th,td{padding:10px 16px;border:1px solid #dce1e8;text-align:right}th:first-child{text-align:left}thead{background:#edf2f8}.definitions td{text-align:left;vertical-align:top}.definitions th{width:190px;vertical-align:top}p{max-width:1000px}</style><h1>VQA 指标报告</h1>'
        + "".join(sections)
        + explanation
        + "</html>"
    )
    (WORK / "report.html").write_text(doc)


if __name__ == "__main__":
    gate = WORK / "evaluation_start_gate.json"
    if gate.exists() and read(gate).get("allow_start") is False:
        raise SystemExit(
            "Evaluation is paused by the user; no alignment or scoring stage will start"
        )
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["align", "merge"])
    a = p.parse_args()
    globals()[a.stage]()
