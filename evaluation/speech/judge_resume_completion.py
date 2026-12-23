"""Review old replies ending during irrelevant cues, after time projection."""

import collections
import sys
from paths import BASE, WORK

sys.path[:0] = [str(BASE.parent), str(BASE / "runner")]
from prepare_observations import jobs, read, jsonl, write
from hfd_bench.event_context import contextual_event
from hfd_bench.metrics.interaction import evaluate_event
from resume_policy import candidate, request, digest, POLICY
from resume_completion_judge import run
from tail_api import BudgetClient


def review():
    requests = []
    by_job = {}
    selected = []
    for job in jobs():
        if job["task"] not in ("backchannel", "third-party"):
            continue
        selected.append(job)
        folder = WORK / "sessions" / job["model"] / job["id"]
        p = read(folder / "projections.json")
        legacy = read(folder / "legacy.json")
        es = jsonl(folder / "events.jsonl")
        obs = dict(
            attempted=True,
            supported=True,
            segments=p["segments"],
            observed_until=legacy["observed_until"],
            source_group=job["source_group"],
            timing_domain=legacy["timing_domain"],
        )
        epochs = read(folder / "request_epochs.json")
        local = []
        for e in es:
            scoped = contextual_event(e, es, legacy["observed_until"])
            if (
                abs(e["valid_until"] - legacy["input_duration"]) < 1e-6
                and scoped["valid_until"] == e["valid_until"]
            ):
                scoped["valid_until"] = legacy["observed_until"]
            evidence = candidate(scoped, obs, evaluate_event(scoped, obs))
            if evidence is None:
                continue
            questions = {x["question"] for x in epochs if x["intent_id"] == e["target"]}
            if len(questions) != 1:
                raise ValueError("Resume question must be unambiguous")
            req = request(evidence, questions.pop())
            req.update(model_label=job["model"])
            requests.append(req)
            local.append(req)
        by_job[job["model"], job["id"]] = local
    write(WORK / "resume_completion_requests.json", requests)
    out = WORK / "resume_completion_responses.jsonl"
    client = BudgetClient(WORK) if requests else None
    info = run(requests, out, client)
    responses = {r["request_sha256"]: r for r in jsonl(out)}
    for job in selected:
        values = [responses[digest(r)] for r in by_job[job["model"], job["id"]]]
        write(
            WORK / "sessions" / job["model"] / job["id"] / "resume_completion.json",
            dict(policy=POLICY, judgments=values),
        )
    counts = collections.Counter(r["result"]["completion"] for r in responses.values())
    write(
        WORK / "resume_completion_status.json",
        dict(state="complete", policy=POLICY, sessions=len(selected), counts=dict(counts), **info),
    )


if __name__ == "__main__":
    gate = WORK / "evaluation_start_gate.json"
    if gate.exists() and read(gate).get("allow_start") is False:
        raise SystemExit("Evaluation paused")
    review()
