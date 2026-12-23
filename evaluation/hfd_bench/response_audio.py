"""Request-level content and utterance-level acoustics use separate units."""

from .io import digest
from .detectors.requests import request_epochs, owner


def candidates(row, events, event, segments, duration, observed_until, protocol="A"):
    if protocol == "B":
        return [x for x in segments if x.get("event_id") == event["event_id"]]
    epochs = request_epochs(row, events)
    epoch = next(q for q in epochs if q["request_id"] == event["event_id"])
    end = event.get("valid_until", duration)
    if abs(end - duration) < 1e-6:
        end = observed_until
    result = []
    for segment in segments:
        if (
            segment.get("kind") in ("backchannel", "silence")
            or segment["start"] > end
            or segment["end"] < epoch["input_start"]
        ):
            continue
        if owner(segment, epochs) != event["event_id"]:
            continue
        s = dict(segment)
        if s["end"] > end:
            s["complete"] = False
            words = s.get("asr_alignment", {}).get("words", [])
            offset = s.get("audio_offset_seconds")
            if offset is not None:
                s["asr"] = "".join(
                    w["text"]
                    for w in words
                    if w.get("timestamp", [None, None])[1] is not None
                    and offset + w["timestamp"][1] <= end + 1e-6
                )
            else:
                s["asr"] = None
        result.append(s)
    return sorted(result, key=lambda s: s["start"])


def aggregate(utterances):
    if not utterances:
        return None
    evidence = [
        dict(audio_sha256=u.get("audio_sha256"), start=u["start"], end=u["end"], asr=u.get("asr"))
        for u in utterances
    ]
    return dict(
        audio_present=any(u.get("audio_present") for u in utterances),
        complete=any(u.get("complete") for u in utterances),
        asr=" ".join(u["asr"] for u in utterances)
        if all(u.get("asr") is not None for u in utterances)
        else None,
        intended_text=None,
        audio_sha256=digest(evidence),
        evidence=evidence,
        evidence_scope="actual request-owned utterances; aggregate hash is not a waveform hash",
    )


def score_response(event, utterances, reference, *, protocol="A", judge=None):
    from .metrics.speech_quality import score_answer

    actual = aggregate(utterances)
    result = score_answer(event, actual, reference, protocol=protocol, judge=judge)

    audios = []
    for u in utterances:
        if not u.get("complete") or not u.get("audio_present"):
            continue
        audio = score_answer(event, u, reference, protocol=protocol)
        audio.update(
            utterance_id=u["utterance_id"],
            audio_sha256=u["audio_sha256"],
            audio_path=u["audio_path"],
        )
        audio.pop("AnswerAcc", None)
        audio.pop("answer_decision", None)
        audios.append(audio)
    result["audio_rows"] = audios
    result["coverage"] = bool(audios)
    result["observed_utterances"] = len(utterances)
    result["content_evidence"] = actual
    return result
