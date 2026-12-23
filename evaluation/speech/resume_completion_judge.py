"""Budgeted Qwen3-VL-Plus completion review, without reference-answer input."""

import concurrent.futures
import json
import time
from resume_policy import digest, JUDGE_MODEL

REVIEW_STRATEGY = "completion_with_single_consistency_review_v1"
REVIEW_PROMPT = """Review the previous speech-completion verdict against the following scoring definition. You are correcting category errors, not judging answer accuracy.
Question ownership is already resolved. A COMPLETE answer may be factually wrong, vague, redundant, about a misnamed object, or a short elliptical phrase.
Location answers such as "near the entrance" or "on the table" do NOT need a subject, predicate or main clause. Count phrases do NOT need "only". A trailing ASR comma does NOT imply an unfinished answer.
Missing extra specificity requested by the question belongs to answer quality, not speech truncation. A fully stated but uninformative answer is still a completed utterance.
INCOMPLETE requires an actual open construction in the spoken words: e.g. a copula with no value, a preposition with no object, or an explicitly promised list item not given. Do not invent a missing continuation.
If the previous reason is based on wrong objects/facts, lack of a main clause in a valid short answer, or insufficient detail rather than an open spoken construction, correct that error.
Use the old question and actual transcript together. Do not infer unheard words; unintelligible speech remains uncertain.
Return JSON {"completion":"complete"|"incomplete"|"uncertain", "reason":"brief audit of the actual spoken ending"}.
"""


def parse(text):
    text = text.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    elif text.startswith("```\n") and text.endswith("```"):
        text = text[4:-3].strip()

    def unique(pairs):
        value = {}
        for k, v in pairs:
            if k in value:
                raise ValueError("Duplicate completion field: " + k)
            value[k] = v
        return value

    value = json.loads(text, object_pairs_hook=unique)
    if (
        not isinstance(value, dict)
        or value.get("completion") not in ("complete", "incomplete", "uncertain")
        or not isinstance(value.get("reason"), str)
    ):
        raise ValueError("Invalid completion decision")
    return value


def run(requests, output, client, workers=4):
    """Raw API failures/invalid JSON stop execution; only semantic doubt is N/A."""
    from hfd_bench.io import read_jsonl, write_jsonl, write_json

    previous = (
        {
            r["request_sha256"]: r
            for r in read_jsonl(output)
            if r.get("review_strategy") == REVIEW_STRATEGY
            and r.get("review_prompt_sha256") == digest(REVIEW_PROMPT)
        }
        if output.exists()
        else {}
    )
    pending = [r for r in requests if digest(r) not in previous]

    def one(req):
        assert req["input_sha256"] == digest(req["input"]) and req["prompt_sha256"] == digest(
            req["prompt"]
        )
        assert req["judge_model"] == JUDGE_MODEL
        raw = client.invoke(
            "resume_completion", req["prompt"], req["input"], model=JUDGE_MODEL, max_tokens=512
        )
        result = parse(raw["raw"]["text"])
        review = None
        if result["completion"] in ("incomplete", "uncertain"):
            check = client.invoke(
                "resume_completion_consistency_review",
                REVIEW_PROMPT,
                dict(**req["input"], previous_decision=result),
                model=JUDGE_MODEL,
                max_tokens=512,
            )
            review = dict(
                initial_result=result,
                initial_api_request_sha256=raw["request_sha256"],
                reviewed_result=parse(check["raw"]["text"]),
                review_api_request_sha256=check["request_sha256"],
            )
            result = review["reviewed_result"]
        return dict(
            request_sha256=digest(req),
            evidence_sha256=req["evidence_sha256"],
            event_id=req["event_id"],
            policy=req["policy"],
            result=result,
            api_request_sha256=raw["request_sha256"],
            judge_identity=dict(
                backend="api", model=JUDGE_MODEL, response_model=raw["raw"].get("model")
            ),
            prompt_sha256=req["prompt_sha256"],
            input_sha256=req["input_sha256"],
            review_strategy=REVIEW_STRATEGY,
            review_prompt_sha256=digest(REVIEW_PROMPT),
            consistency_review=review,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, r) for r in pending]
        for f in concurrent.futures.as_completed(futures):
            value = f.result()
            previous[value["request_sha256"]] = value
            write_jsonl(output, [previous[digest(r)] for r in requests if digest(r) in previous])
            write_json(
                output.with_suffix(".status.json"),
                dict(
                    state="running",
                    requests=len(requests),
                    completed=sum(digest(r) in previous for r in requests),
                    updated_at=time.time(),
                ),
            )
    write_jsonl(output, [previous[digest(r)] for r in requests])
    info = dict(
        requests=len(requests),
        completed=len(requests),
        cached=len(requests) - len(pending),
        model=JUDGE_MODEL,
    )
    write_json(
        output.with_suffix(".status.json"), dict(state="complete", updated_at=time.time(), **info)
    )
    return info
