"""Separate request ownership from semantic intent and answer truth."""

from ..data.delivery import json_pointer
from .semantic_io import intent_request


def request_epochs(row, events):
    epochs = []
    for e in events:
        if e["branch"] != "speech" or not any(o["type"] == "start" for o in e["ops"]):
            continue
        ref = e.get("intent_ref")
        value = json_pointer(row, ref) if ref else row["qa"]
        text = (
            value
            if isinstance(value, str)
            else value.get(
                "spoken_text",
                value.get("question", value.get("audio", {}).get("text", value.get("text"))),
            )
        )
        matching = []
        kinds = (
            ("revised_question",)
            if e["task"] == "hesitation"
            else ("new_question",)
            if e.get("subtype") == "replace"
            else ("followup_request",)
            if e.get("subtype") == "restart"
            else ("final_question", "question_prefix", "question_suffix")
        )
        for item in row["duplex"]["inputs"]:
            if item["kind"] in kinds:
                matching.append(item)
        a = min((x["start"] for x in matching), default=e["span"][0])
        b = max((x["end"] for x in matching), default=e["span"][1])
        epochs.append(
            dict(
                request_id=e["event_id"],
                intent_id=e["target"],
                question=text,
                input_start=a,
                input_end=b,
            )
        )
    for item in row["duplex"]["inputs"]:
        if item["kind"] == "cancelled_question":
            epochs.append(
                dict(
                    request_id=f"{row['id']}:cancelled",
                    intent_id=f"qa:{row['id']}:cancelled",
                    question=item.get("spoken_text", item["audio"]["text"]),
                    input_start=item["start"],
                    input_end=item["end"],
                    utterance_complete=item.get("utterance_complete", True),
                    requires_answer=False,
                    trace_only=True,
                )
            )
    return sorted(epochs, key=lambda q: (q["input_start"], q["request_id"]))


def questions_for_events(row, events):
    result = {}
    for q in request_epochs(row, events):
        if q["intent_id"] not in result:
            result[q["intent_id"]] = q
    return list(result.values())


def owner(utterance, epochs):
    candidates = [q for q in epochs if q["input_start"] <= utterance["input_cutoff"] + 1e-6]
    return candidates[-1]["request_id"] if candidates else None


def semantic_requests(row, events, segments, config, input_context=()):
    questions = questions_for_events(row, events)
    epochs = request_epochs(row, events)
    requests = []
    for segment in segments:
        segment["request_id"] = owner(segment, epochs)
        segment["request_attribution"] = (
            "latest started request at actual generation input cutoff; not answer correctness"
        )
    for s in segments:
        previous = [
            {k: p.get(k) for k in ("utterance_id", "asr", "start", "end", "input_cutoff")}
            for p in segments
            if p["start"] < s["start"]
        ]
        context = []
        for item in input_context:
            if item["span"][0] > s["input_cutoff"]:
                continue
            text = (
                item.get("transcript")
                if item["span"][1] <= s["input_cutoff"]
                else "".join(
                    w["text"]
                    for w in item.get("words", [])
                    if w.get("end") is not None and w["end"] <= s["input_cutoff"]
                )
            )
            context.append(
                dict(
                    span=item["span"],
                    arrived_transcript=text,
                    input_complete=item["span"][1] <= s["input_cutoff"],
                    source="actual microphone ASR; cropped source text is never substituted",
                )
            )
        request = intent_request(
            s, questions, config, previous_outputs=previous, input_context=context
        )
        request["session_id"] = events[0]["session_id"] if events else row["session"]["session_id"]
        requests.append(request)
    return requests
