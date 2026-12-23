"""Conservative partial timeline recovery; never invent missing action labels."""

import json
import math
import copy


def partial_rows(raw, duration, strict_parser):

    try:
        return strict_parser(raw, duration), "strict"
    except (ValueError, TypeError, KeyError):
        pass
    if raw.get("status") != "ok":
        raise ValueError("Inference failed")
    text = raw["response"].strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        rows = []
        decoder = json.JSONDecoder()
        remaining = text.strip()
        while remaining:
            row, end = decoder.raw_decode(remaining)
            if not isinstance(row, (list, dict)):
                raise ValueError("Non-interval JSON value")
            rows.append(row)
            remaining = remaining[end:]
            if remaining and not (remaining[0].isspace() or remaining[0] == ","):
                raise ValueError("Invalid JSON interval separator")
            remaining = remaining.lstrip()
            if remaining.startswith(","):
                remaining = remaining[1:].lstrip()
                if not remaining:
                    raise ValueError("Trailing separator")
    if isinstance(rows, list) and len(rows) == 5 and isinstance(rows[0], (float, int)):
        rows = [rows]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Empty segmentation")
    valid = []
    for row in rows:
        if isinstance(row, dict):
            m = row.get("motion", row.get("kind"))
            role = row.get("role", m if m in ("new", "continue", "restart") else "new")
            kind = "motion" if m in ("new", "continue", "restart", "motion") else m
            row = [
                row.get("start_seconds", row.get("start")),
                row.get("end_seconds", row.get("end")),
                kind,
                row.get("description", ""),
                role,
            ]
        if isinstance(row, list) and len(row) == 4 and row[2] == "still":
            row = [*row, "new"]
        if not isinstance(row, list) or len(row) != 5:
            raise ValueError("Expected five fields")
        a, b = float(row[0]), float(row[1])
        if (
            not math.isfinite(a + b)
            or a < 0
            or b <= a
            or b > duration + 0.4
            or row[2] not in ("motion", "still")
            or row[4] not in ("new", "continue", "restart")
            or not isinstance(row[3], str)
            or not row[3].strip()
        ):
            raise ValueError("Invalid segmentation row")
        if valid and a < valid[-1][1] - 1e-8:
            raise ValueError("Overlapping intervals")
        b = min(b, duration)
        if b <= a:
            raise ValueError("Outside video")
        valid.append([a, b, *row[2:]])

    return valid, "partial_explicit_intervals"


def subtract(a, b, spans):
    pieces = [(a, b)]
    for x, y in sorted(spans):
        next_pieces = []
        for lo, hi in pieces:
            if y <= lo or x >= hi:
                next_pieces.append((lo, hi))
                continue
            if lo < x:
                next_pieces.append((lo, min(x, hi)))
            if y < hi:
                next_pieces.append((max(y, lo), hi))
        pieces = next_pieces
    return [(a, b) for a, b in pieces if b - a > 1e-8]


def clip_segments(segments, removed):
    result = []
    for seg in segments:
        for a, b in subtract(seg["start"], seg["end"], removed):
            item = copy.deepcopy(seg)
            item.update(start=a, end=b)
            result.append(item)
    return result


def merge_segments(segments, fps, frames):
    merged = []
    for seg in sorted(segments, key=lambda x: (x["start"], x["end"])):
        seg = copy.deepcopy(seg)

        if (
            merged
            and abs(seg["start"] - merged[-1]["end"]) < 1e-8
            and seg["kind"] == merged[-1]["kind"]
            and seg.get("intent_id") == merged[-1].get("intent_id")
            and seg.get("role") != "restart"
        ):
            merged[-1]["end"] = seg["end"]
            merged[-1]["includes_recovery"] = True
        else:
            merged.append(seg)
    for seg in merged:
        seg.update(
            source_start_frame=int(math.floor(seg["start"] * fps)),
            source_end_frame_exclusive=min(frames, int(math.ceil(seg["end"] * fps))),
        )
    return merged
