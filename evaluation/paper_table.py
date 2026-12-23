"""Compute the paper's interaction cells from final event-level results."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tools import canonical_formatter as formatter


def read_events(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def summarize(events, branch, benchmark):
    root = Path(benchmark)
    groups = defaultdict(list)
    cases = set(json.loads((root / "case_ids.json").read_text()))
    for e in events:
        if e["branch"] != branch or e["session_id"] not in cases:
            raise ValueError("Unexpected event stream")
        groups[e["session_id"]].append(e)
    ids = {e["event_id"] for e in events}
    if not groups or len(ids) != len(events):
        raise ValueError("Missing or duplicate event data")
    if branch == "motion":
        reference = read_events(root / "motion/benchmark/events.jsonl")
        if len(events) != 2611 or ids != {e["event_id"] for e in reference}:
            raise ValueError("Supply all 2,611 motion event results")
    formatter.MODELS = {branch: ["candidate"]}
    items = [dict(events={branch: {"candidate": v}}) for _, v in sorted(groups.items())]
    (result,) = formatter.comparison_rows(items)
    for cell in result["cells"]:
        cell.pop("best", None)
        cell.pop("partial_value", None)
        cell["unit"] = "seconds" if cell["latency_observed_only"] else "percent"
        if cell["latency_observed_only"]:
            cell["paper_denominator"] = cell["observed"]
        elif branch == "motion":
            bounds = cell.get("bounds_percent")
            higher = formatter.upward(cell["task"], cell["metric"])
            cell["value"] = bounds[0 if higher else 1] if bounds else None
            cell["paper_denominator"] = cell["denominator"]
        else:
            cell["value"] = cell.get("diagnostic_known_subset_percent")
            cell["paper_denominator"] = cell["observed"]
    result["input_sessions"] = len(cases)
    result["scored_sessions"] = len(groups)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=["motion", "speech"])
    parser.add_argument("events", type=Path)
    parser.add_argument("--benchmark", type=Path, default=Path("data/bench"))
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(read_events(args.events), args.branch, args.benchmark),
            indent=2,
            allow_nan=False,
        )
    )
