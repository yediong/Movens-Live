"""Adapt delivered native recordings; never infer missing delivery timestamps."""

import copy
from functools import lru_cache
import json
from pathlib import Path

from paths import CFG, MANIFEST, REFERENCES, WORK


def read(p):
    return json.loads(Path(p).read_text())


def jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


@lru_cache(maxsize=1)
def references():
    return {r["id"]: r for r in jsonl(REFERENCES)}


@lru_cache(maxsize=1)
def jobs():
    rows = jsonl(MANIFEST)
    ids = {r["sample_id"] for r in rows}
    groups = read(REFERENCES.parent / "source_groups.json")
    assert len(rows) == 1024 and len(ids) == 1024 and set(references()) == ids
    selected = CFG.get("sample_ids")
    if selected:
        assert set(selected) <= ids
        rows = [r for r in rows if r["sample_id"] in set(selected)]
    out = []
    for model, folder in CFG["runs"].items():
        assert model.replace("_", "").replace("-", "").isalnum(), "Invalid model label"
        for item in rows:
            sid = item["sample_id"]
            ref = references()[sid]
            out.append(
                dict(
                    model=model,
                    id=sid,
                    task=item["visual_task"],
                    stop_only=any(e.get("subtype") == "stop-only" for e in ref["portable_events"]),
                    language="zh" if item["language"] == "Chinese" else "en",
                    source_group=groups[sid],
                    results=str(Path(folder) / sid / "results.json"),
                    expected_video_sha256=item["model_input_sha256"],
                    origin="fresh_native_adaptive",
                )
            )
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "jobs.jsonl").write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in out))
    return out


def actual_row(job, data):
    assert data["schema_version"] == "hfd_native_stream_v2"
    assert data["source_video_sha256"] == job["expected_video_sha256"], (
        "Inference did not use the delivered stimuli"
    )
    row = copy.deepcopy(references()[job["id"]])
    original_duration = row["session"]["duration_seconds"]
    events = copy.deepcopy(row.pop("portable_events"))
    row.pop("portable_input_asr", None)
    duration = float(data["schedule"]["observed_input_until"])
    row["session"]["duration_seconds"] = duration
    actual = data["schedule"]["inputs"]
    assert len(actual) == len(row["duplex"]["inputs"])
    for source, delivered in zip(row["duplex"]["inputs"], actual):
        assert source["kind"] == delivered["kind"]
        source["actual_input_record"] = copy.deepcopy(delivered)
        if delivered["delivered"]:
            source["start"] = delivered["actual_start"]
            source["end"] = delivered["actual_end"]
        else:
            source.update(start=duration + 1, end=duration + 1, not_delivered=True)
    suppressed = set()
    actual_valid_bounds = set()
    for pair in data["schedule"]["pairs"]:
        incoming = next(e for e in events if e["event_id"] == pair["event_id"])
        old_i = pair["old_input_index"]
        old_original = references()[job["id"]]["duplex"]["inputs"][old_i]
        old_events = [
            e
            for e in events
            if e["task"] == "turn-taking" and abs(e["span"][0] - old_original["start"]) < 1e-6
        ]
        if "old_start" in pair:
            row["duplex"]["inputs"][old_i]["end"] = pair["old_end"]
            for e in old_events:
                e["span"] = [pair["old_start"], pair["old_end"]]
        else:
            suppressed.update(e["event_id"] for e in old_events)
        if pair["state"] != "triggered":
            suppressed.add(incoming["event_id"])
            for e in old_events:
                e["valid_until"] = duration
                actual_valid_bounds.add(e["event_id"])
            continue
        scheduled = [actual[i] for i in pair["incoming_input_indices"]]
        incoming["span"] = [
            min(x["actual_start"] for x in scheduled),
            max(x["actual_end"] for x in scheduled),
        ]
        row["duplex"]["inputs"][old_i]["end"] = pair["old_end"]
        for e in old_events:
            e["span"] = [pair["old_start"], pair["old_end"]]
            if incoming["task"] == "interruption":
                e["valid_until"] = incoming["span"][0]
                actual_valid_bounds.add(e["event_id"])

        for ref in incoming.get("refs", []):
            prefix = "/duplex/controls/"
            if ref.startswith(prefix):
                index = int(ref[len(prefix) :].split("/")[0])
                control = row["duplex"]["controls"][index]
                offset = incoming["span"][0] - control["onset"]
                control["onset"] = incoming["span"][0]
                if control.get("effective") is not None:
                    control["effective"] += offset
        incoming["actual_pair"] = copy.deepcopy(pair)
    events = [e for e in events if e["event_id"] not in suppressed]
    for e in events:
        e["session_id"] = job["id"]
        if e["event_id"] in actual_valid_bounds:
            continue

        for original, moved in zip(references()[job["id"]]["duplex"]["inputs"], actual):
            if abs(e["valid_until"] - original["start"]) < 1e-6:
                e["valid_until"] = moved["actual_start"] if moved["delivered"] else duration
                break
        if abs(e["valid_until"] - original_duration) < 1e-6 or e["valid_until"] > duration:
            e["valid_until"] = duration

    shared = WORK / "shared" / job.get("model", "unlabeled") / job["id"]
    shared.mkdir(parents=True, exist_ok=True)
    (shared / "input_asr.json").write_text(
        json.dumps(references()[job["id"]].get("portable_input_asr", {}), ensure_ascii=False)
    )
    return row, events, duration


def request_epochs(row, events):
    """Use event-local input references, including each pair of a future multi-pair session."""
    from hfd_bench.detectors.requests import request_epochs as native
    from hfd_bench.data.delivery import json_pointer

    out = []
    for event in events:
        indices = []
        for ref in event.get("refs", []):
            prefix = "/duplex/inputs/"
            if ref.startswith(prefix):
                try:
                    indices.append(int(ref[len(prefix) :].split("/")[0]))
                except ValueError:
                    pass
        local = copy.deepcopy(row)
        local_event = copy.deepcopy(event)
        if event.get("intent_ref"):
            local["_event_question"] = copy.deepcopy(json_pointer(row, event["intent_ref"]))
            local_event["intent_ref"] = "/_event_question"
        if indices:
            local["duplex"]["inputs"] = [
                row["duplex"]["inputs"][i]
                for i in indices
                if not row["duplex"]["inputs"][i].get("not_delivered")
            ]
        local["duplex"]["inputs"] = [
            x for x in local["duplex"]["inputs"] if x["kind"] != "cancelled_question"
        ]
        out.extend(native(local, [local_event]))
    for i in row["duplex"]["inputs"]:
        if i["kind"] == "cancelled_question" and not i.get("not_delivered"):
            out.append(
                dict(
                    request_id=row["id"] + ":cancelled",
                    intent_id="qa:" + row["id"] + ":cancelled",
                    question=i.get("spoken_text", i["audio"]["text"]),
                    input_start=i["start"],
                    input_end=i["end"],
                    utterance_complete=i.get("utterance_complete", True),
                    requires_answer=False,
                    trace_only=True,
                )
            )
    return sorted(out, key=lambda q: (q["input_start"], q["request_id"]))
