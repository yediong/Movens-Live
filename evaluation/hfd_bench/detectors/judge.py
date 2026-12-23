"""Versioned offline judge request/response interface. API execution stays on Mac."""

from pathlib import Path
from ..io import digest


def request(question, answer, candidate, config, *, event_id):
    if not config.get("model") or not config.get("revision"):
        raise ValueError("Judge model and exact revision are required")
    prompt = Path(config["prompt"]).read_text()
    content = dict(question=question, reference=answer, candidate_transcript=candidate)
    return dict(
        event_id=event_id,
        model=config["model"],
        revision=config["revision"],
        prompt=prompt,
        prompt_sha256=digest(prompt),
        input=content,
        input_sha256=digest(content),
    )


def validate_judgment(req, response):
    if (
        response.get("input_sha256") != req["input_sha256"]
        or response.get("model") != req["model"]
        or response.get("revision") != req["revision"]
    ):
        raise ValueError("Judge response does not match frozen request")
    if type(response.get("correct")) not in (bool, type(None)):
        raise ValueError("Judge correct must be bool or null")
    return response


def calibrate_judge(human_rows, judge_rows):
    """Compare fixed event IDs on a manually reviewed calibration set."""
    human = {r["event_id"]: r for r in human_rows}
    judge = {r["event_id"]: r for r in judge_rows}
    ids = sorted(set(human) & set(judge))
    if any(human[i].get("split") != "val" or not human[i].get("human_reviewed") for i in ids):
        raise ValueError("Judge calibration requires human-reviewed Val labels")
    known = [i for i in ids if human[i]["correct"] is not None and judge[i]["correct"] is not None]
    n = len(known)
    if not n:
        return dict(n=0, agreement=None, kappa=None)
    agreement = sum(human[i]["correct"] == judge[i]["correct"] for i in known) / n
    ph = sum(bool(human[i]["correct"]) for i in known) / n
    pj = sum(bool(judge[i]["correct"]) for i in known) / n
    chance = ph * pj + (1 - ph) * (1 - pj)
    return dict(
        n=n, agreement=agreement, kappa=(agreement - chance) / (1 - chance) if chance < 1 else None
    )
