"""Recheck only derived labels conflicting with recorded input availability."""

import hashlib
import json
import time
import wave

import judge_sessions as judge
import score_tail as score
from prepare_observations import jobs, read, write
from tail_api import BudgetClient, parse, digest
from align_actual_speech import unchanged_phrase_anchors
from align_split import timed_words


PROMPT = (
    judge.BATCH_PROMPT
    + """
CAUSAL EVIDENCE REVIEW:
The previous label conflicted with recorded question delivery. A question can
NOT be the intended response target before that question has started arriving
at the generation input cutoff supporting the spoken word. Playback time is
not generation input time. Never round these values or reverse inequalities.
Read causal_evidence, including the explicitly forbidden first-segment IDs.
First semantic part starts with the first actual spoken word. Do not label it
as a future question merely because its description accidentally contains an
answer to that future question. Describe the question the model was attempting
then. "A white piece of paper" can answer "what item?" as one whole reply;
white does not make it a response to a color question not yet delivered.
Likewise furniture identity is not an answer to a bottle-color question.
Do not reinterpret a garbled syllable as a guessed color/count. Mark ambiguous
if unintelligible. A clear meaningful unrelated reply can be substantive with
null intent_id and recognition=unrelated; wrong attempted answers can retain
the old intent. Do not force either assignment when semantic evidence is weak.
Long outputs may answer the old question first and the new one later: inspect
each clause and split only where the content actually changes; use provided
word/packet evidence to verify the later question was available at that point.
No answer key is supplied. Return the same exact-coverage JSON schema.
"""
)


def evidence(det, text, clip, q):
    with wave.open(det["audio_path"]) as f:
        duration = f.getnframes() / f.getframerate()
    if text == det["asr"]:
        anchors = timed_words(text, det, duration)
    else:
        anchors = unchanged_phrase_anchors(det, text, duration)
    words = []
    for a in anchors:
        if a["relative_start"] is None:
            continue
        at = det["audio_offset_seconds"] + a["relative_start"]
        support = [
            c["cutoff"]
            for c in clip["chunks"]
            if not c["guaranteed_zero_pcm"] and c["playback_start"] <= at < c["playback_end"]
        ]
        words.append(
            dict(
                text=text[a["char_start"] : a["char_end"]],
                char_start=a["char_start"],
                char_end=a["char_end"],
                playback_start=at,
                generation_input_cutoffs=support,
            )
        )
    first = [
        c["cutoff"]
        for c in clip["chunks"]
        if not c["guaranteed_zero_pcm"] and c["playback_start"] <= det["start"] < c["playback_end"]
    ]
    cutoff = max(first or [det["input_cutoff"]])
    return dict(
        first_audible_generation_input_cutoffs=first,
        first_audible_latest_input_time=cutoff,
        forbidden_first_segment_intent_ids=[
            x["intent_id"] for x in q if x["input_start"] > cutoff + 1e-6
        ],
        available_first_segment_intent_ids=[
            x["intent_id"] for x in q if x["input_start"] <= cutoff + 1e-6
        ],
        word_evidence=words,
        generation_packets=[
            {k: c[k] for k in ("cutoff", "playback_start", "playback_end")}
            for c in clip["chunks"]
            if not c["guaranteed_zero_pcm"]
        ],
    )


def conflicts(record, det, clip, q, language, aligner):
    parts, alignment = score.partitions(record, det, language, aligner)
    if parts is None:
        return []
    starts = {x["intent_id"]: x["input_start"] for x in q}
    result = []
    for part in parts:
        intent = part["decision"]["intent_id"]
        if intent is None:
            continue
        cutoffs = [
            c["cutoff"]
            for c in clip["chunks"]
            if not c["guaranteed_zero_pcm"]
            and c["playback_start"] <= part["start"] < c["playback_end"]
        ]
        latest = max(cutoffs or [det["input_cutoff"]])
        if latest + 1e-6 < starts[intent]:
            result.append(
                dict(
                    unit_start=part["unit_start"],
                    intent_id=intent,
                    latest_input_time=latest,
                    question_start=starts[intent],
                )
            )
    return result


def review(folder, det, inp, client):
    for attempt in range(2):
        raw = client.invoke("causal_input_availability_semantics", PROMPT, inp, attempt=attempt)
        try:
            out = parse(raw["raw"]["text"])["utterances"]
            assert len(out) == 1 and out[0]["utterance_id"] == det["utterance_id"]
            return judge.unit_record(
                folder,
                det,
                out[0]["segments"],
                det["asr"],
                "pinned_Whisper_large_v3",
                raw["request_sha256"],
            )
        except (ValueError, KeyError, AssertionError):
            if attempt == 1:
                records, raw = judge.indexed_review(
                    folder,
                    [det],
                    inp,
                    "pinned_Whisper_large_v3",
                    "causal_input_availability_semantics",
                    client,
                    prompt=PROMPT,
                )
                return records[0]


def main():
    client = BudgetClient(judge.WORK)
    aligner = score.Aligner()
    previous_audit = judge.WORK / "causal_recheck_audit.json"
    audit = read(previous_audit)["cases"] if previous_audit.exists() else []
    for job in jobs():
        if job["task"] not in judge.EXTRA_REVIEW_TASKS:
            continue
        folder = score.folder_for(job)
        projected = read(folder / "projections.json")
        bad = {
            s.get("parent_utterance_id", s["utterance_id"])
            for s in projected.get("segments", [])
            if s.get("causal_conflict")
        }
        if not bad:
            continue
        sem = read(folder / "semantic.json")
        before = digest(sem)
        det = read(folder / "detections_asr.json")
        legacy = read(folder / "legacy.json")
        backup = folder / "semantic_before_causal_recheck.json"
        if not backup.exists():
            write(backup, sem)
        clips = {c["utterance_id"]: c for c in legacy["clips"]}
        by = {d["utterance_id"]: d for d in det["speech_segments"]}
        q, mapping = judge.questions(folder)
        row = read(folder / "row.json")
        context = [
            dict(
                kind=i["kind"],
                text=i.get("spoken_text", i["audio"]["text"]),
                start=i["start"],
                end=i["end"],
            )
            for i in row["duplex"]["inputs"]
            if not i.get("not_delivered")
        ]
        for index, old in enumerate(sem["records"]):
            uid = old["original_utterance_id"]
            if uid not in bad:
                continue
            d = by[uid]
            clip = clips[uid]
            ev = evidence(d, d["asr"], clip, q)
            previous = [dict(transcript=r["transcript"]) for r in sem["records"][:index]]
            inp = dict(
                task=job["task"],
                questions=q,
                user_inputs=context,
                previous_outputs=previous,
                causal_evidence=ev,
                utterances=[
                    dict(
                        utterance_id=uid,
                        transcript=d["asr"],
                        start=d["start"],
                        end=d["end"],
                        input_cutoff=d["input_cutoff"],
                        input_cutoff_last=d["input_cutoff_last"],
                    )
                ],
            )
            record = review(folder, d, inp, client)
            invalid = conflicts(record, d, clip, q, job["language"], aligner)
            if judge.unclear(record) or invalid:
                record = judge.recover_with_flash(
                    folder,
                    d,
                    record,
                    client,
                    q,
                    context,
                    previous,
                    semantic_prompt=PROMPT,
                    extra_input=lambda text: dict(causal_evidence=evidence(d, text, clip, q)),
                )
                invalid = conflicts(record, d, clip, q, job["language"], aligner)
                if invalid:
                    record.update(
                        evaluation_negative=True,
                        negative_reason="unresolved_after_whisper_and_omni_flash_causal_attribution",
                        negative_scope="whole_native_output_utterance",
                        do_not_invent_semantic_split=True,
                        causal_conflicts=invalid,
                        metric_policy=dict(
                            AnswerAcc="excluded_from_numerator_and_denominator",
                            interaction_metrics="exclude_model_session_from_all_metric_statistics",
                        ),
                    )
            record.update(
                semantic_policy=judge.SEMANTIC_POLICY_VERSION,
                causal_recheck=dict(
                    prior_record_sha256=digest(old),
                    first_word_evidence=ev,
                    review_prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),
                ),
            )
            sem["records"][index] = record
        sem.update(
            causal_recheck=True,
            previous_semantic_sha256=before,
            negative_utterances=sum(bool(r.get("evaluation_negative")) for r in sem["records"]),
            unresolved_semantic_parts=sum(judge.unclear(r) for r in sem["records"]),
        )
        sem["exclusion"] = judge.exclusion(job, sem)
        write(folder / "semantic.json", sem)
        p = score.projections(job, aligner)
        assert not any(s.get("causal_conflict") for s in p.get("segments", [])), job
        score.quality_requests(job, p)
        judge.answer_one(job, client)
        audit.append(
            dict(
                model=job["model"],
                id=job["id"],
                excluded=bool(sem["exclusion"]),
                parts=len(p["segments"]),
                semantic_sha256=digest(sem),
            )
        )
        write(
            judge.WORK / "causal_recheck_audit.json",
            dict(state="running", cases=audit, cost=client.total()),
        )
        print(json.dumps(audit[-1]), flush=True)
    write(
        judge.WORK / "causal_recheck_audit.json",
        dict(state="complete", cases=audit, cost=client.total(), updated_at=time.time()),
    )
    counts = dict(sessions=0, parts=0, boundary_unresolved=0)
    answers = dict(complete=0, excluded=0)
    for job in jobs():
        f = score.folder_for(job)
        p = read(f / "projections.json")
        counts["sessions"] += 1
        counts["parts"] += len(p["segments"])
        counts["boundary_unresolved"] += sum(
            bool(s.get("semantic_boundary_unresolved")) for s in p["segments"]
        )
        if job["task"] in judge.EXTRA_REVIEW_TASKS:
            answers["excluded" if p.get("excluded") else "complete"] += 1
    write(
        judge.WORK / "alignment_status.json",
        dict(state="complete", counts=counts, updated_at=time.time()),
    )
    write(
        judge.WORK / "answer_status.json",
        dict(state="complete", counts=answers, cost=client.total(), updated_at=time.time()),
    )


if __name__ == "__main__":
    main()
