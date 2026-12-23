"""Unchanged repository Qwen3-4B judging for the other three task families."""

import argparse
import collections
import copy
import fcntl
import json
import sys

from paths import BASE, WORK, GPU_LOCK

sys.path[:0] = [str(BASE.parent), str(BASE / "runner")]
from prepare_observations import jobs, read, jsonl, write
from legacy_eval import config
from hfd_bench.io import digest, write_jsonl
from hfd_bench.local_judge import LocalJudge, parse_decision, _complete_prefix_before_reason
from hfd_bench.detectors.requests import semantic_requests
from hfd_bench.detectors.semantic_io import apply_intent_judgments
from hfd_bench.detectors.judge import request as answer_request
from hfd_bench.metrics.speech_quality import closed_match
from evaluation_scope import TASKS


def selected():
    return [j for j in jobs() if j["task"] not in TASKS]


def folder(job):
    return WORK / "sessions" / job["model"] / job["id"]


def single_character_copy_error(a, b):
    if not isinstance(a, str) or not isinstance(b, str):
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if abs(len(a) - len(b)) != 1:
        return False
    short, long = sorted((a, b), key=len)
    i = 0
    while i < len(short) and short[i] == long[i]:
        i += 1
    return short[i:] == long[i + 1 :]


def identifier_copy_error(a, b):
    if single_character_copy_error(a, b):
        return True
    if not isinstance(a, str) or not isinstance(b, str) or len(a) != len(b) + 2:
        return False

    return any(
        a[:i] + a[i + 2 :] == b
        and (a[max(0, i - 2) : i] == a[i : i + 2] or a[i + 2 : i + 4] == a[i : i + 2])
        for i in range(len(a) - 1)
    )


def repair_identifier(req, response):
    """Repair a sole-question ID typo, preserving all declared semantic fields."""
    if (
        req.get("kind") != "intent"
        or response.get("raw_response", {}).get("parse_error") != "Unknown/future intent"
    ):
        return response
    questions = req["input"]["questions"]
    if len(questions) != 1:
        return response
    text = response["raw_response"]["text"]
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        try:
            value = _complete_prefix_before_reason(text)
        except (ValueError, TypeError):
            return response
    old = value.get("intent_id")
    target = questions[0]["intent_id"]
    if (
        not identifier_copy_error(old, target)
        or old.split(":")[0] != target.split(":")[0]
        or old.split(":")[-1] != target.split(":")[-1]
        or value.get("substantive") is not True
        or value.get("recognition") not in ("identified", "unrelated")
    ):
        return response
    value["intent_id"] = target
    validated, error = parse_decision(req, json.dumps(value, ensure_ascii=False))
    if error:
        return response
    result = copy.deepcopy(response)
    result.update(
        result=validated,
        format_repair=dict(
            method="sole_supplied_question_identifier_copy_error",
            field="intent_id",
            original=old,
            corrected=target,
            semantic_fields_changed=False,
            original_response_sha256=digest(response),
        ),
    )
    return result


def local_requests(stage, requests):
    request_path = WORK / ("original_" + stage + "_requests.jsonl")
    out = WORK / ("original_" + stage + "_responses.jsonl")
    write_jsonl(request_path, requests)
    if requests:
        lock = GPU_LOCK.open("a+")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner = LocalJudge(config(), "cuda:0", batch_size=8, max_input_tokens=8192)
        info = runner.run(request_path, out)
    else:
        write_jsonl(out, [])
        info = dict(requests=0, completed=0)
    write(WORK / ("original_" + stage + "_status.json"), dict(state="complete", **info))
    originals = {r["request_sha256"]: r for r in jsonl(out)}
    repaired = {digest(req): repair_identifier(req, originals[digest(req)]) for req in requests}
    changes = [
        dict(request_sha256=k, **r["format_repair"])
        for k, r in repaired.items()
        if r.get("format_repair")
    ]
    write(WORK / ("original_" + stage + "_format_repairs.json"), changes)
    return repaired


def repair_formats():
    """Reimport completed cached intents without loading a model or editing raw logs."""
    requests = jsonl(WORK / "original_intent_requests.jsonl")
    responses = {r["request_sha256"]: r for r in jsonl(WORK / "original_intent_responses.jsonl")}
    changes = []
    by_job = collections.defaultdict(list)
    for req in requests:
        by_job[req["legacy_model"], req["session_id"]].append(req)
    for job in selected():
        reqs = by_job[job["model"], job["id"]]
        results = [repair_identifier(req, responses[digest(req)]) for req in reqs]
        affected = [
            dict(
                model=job["model"],
                session_id=job["id"],
                request_sha256=r["request_sha256"],
                **r["format_repair"],
            )
            for r in results
            if r.get("format_repair")
        ]
        if not affected:
            continue
        dest = folder(job)
        semantic = read(dest / "semantic.json")
        assert semantic.get("original_repository_pipeline")
        det = apply_intent_judgments(
            copy.deepcopy(read(dest / "detections_asr.json")), reqs, results
        )
        semantic.update(original_speech_segments=det["speech_segments"], format_repairs=affected)
        write(dest / "semantic.json", semantic)
        changes.extend(affected)
    write(WORK / "original_intent_format_repairs.json", changes)
    print(json.dumps(dict(stage="original_intent_format_repairs", count=len(changes))), flush=True)


def semantics():
    c = config()
    requests = []
    sources = {}
    by_job = {}
    identities = {}
    for job in selected():
        dest = folder(job)
        det = copy.deepcopy(read(dest / "detections_asr.json"))

        mic = WORK / "shared" / job["model"] / job["id"] / "input_asr.json"
        if not mic.exists():
            mic = WORK / "shared" / job["id"] / "input_asr.json"
        context = read(mic).get("context", []) if mic.exists() else []
        observed = read(dest / "legacy.json")["observed_until"]
        context = [x for x in context if x["span"][0] < observed]
        reqs = semantic_requests(
            read(dest / "row.json"),
            jsonl(dest / "events.jsonl"),
            det["speech_segments"],
            c["judge"],
            context,
        )
        for req in reqs:
            req["legacy_model"] = job["model"]
        key = (job["model"], job["id"])
        sources[key] = det
        by_job[key] = reqs
        identities[key] = digest(
            dict(
                detections=det,
                requests=reqs,
                version="original_whole_utterance_repository_judge_v1",
            )
        )
        requests.extend(reqs)
    responses = local_requests("intent", requests)
    for job in selected():
        key = job["model"], job["id"]
        reqs = by_job[key]
        det = apply_intent_judgments(sources[key], reqs, [responses[digest(r)] for r in reqs])
        write(
            folder(job) / "semantic.json",
            dict(
                identity=identities[key],
                original_repository_pipeline=True,
                original_speech_segments=det["speech_segments"],
                records=[],
                extra_api_review_used=False,
                source_results_sha256=det["source_results_sha256"],
                semantic_policy="original_repository_Qwen3_4B_whole_utterance",
            ),
        )
    print(
        json.dumps(dict(stage="original_intent", sessions=len(selected()), requests=len(requests))),
        flush=True,
    )


def answers():
    c = config()
    requests = []
    session_requests = {}
    direct = {}
    for job in selected():
        key = job["model"], job["id"]
        rows = read(folder(job) / "quality_requests.json")
        session_requests[key] = rows
        for row in rows:
            actual = row["actual"]
            reference = row["reference"]
            eid = row["event"]["event_id"]
            decision = None
            if (
                actual
                and actual["audio_present"]
                and actual["complete"]
                and actual.get("asr") is not None
            ):
                decision = closed_match(
                    reference["question"], reference["answer"], actual["asr"], reference["language"]
                )
                if decision["correct"] is None:
                    req = answer_request(
                        reference["question"],
                        reference["answer"],
                        actual["asr"],
                        c["judge"],
                        event_id=eid,
                    )
                    req.update(
                        kind="answer",
                        session_id=job["id"],
                        legacy_model=job["model"],
                        audio_sha256=actual["audio_sha256"],
                    )
                    requests.append(req)
                    direct[key, eid] = req
                else:
                    direct[key, eid] = decision
            else:
                direct[key, eid] = None
    responses = local_requests("answer", requests)
    for job in selected():
        key = job["model"], job["id"]
        out = []
        for row in session_requests[key]:
            eid = row["event"]["event_id"]
            value = direct[key, eid]
            request_sha = None
            if value and value.get("kind") == "answer":
                request_sha = digest(value)
                raw = responses[request_sha]
                decision = dict(raw["result"], method="fixed_repository_Qwen3_4B_judge", judge=raw)
            else:
                decision = value
            out.append(
                dict(
                    event_id=eid,
                    decision=decision,
                    request_sha256=request_sha,
                    input_identity=digest(row),
                )
            )
        write(folder(job) / "answer_judgments.json", out)
    print(
        json.dumps(dict(stage="original_answer", sessions=len(selected()), requests=len(requests))),
        flush=True,
    )


if __name__ == "__main__":
    gate = WORK / "evaluation_start_gate.json"
    if gate.exists() and read(gate).get("allow_start") is False:
        raise SystemExit("Evaluation paused by user")
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["semantics", "answers", "repair_formats"])
    args = p.parse_args()
    globals()[args.stage]()
