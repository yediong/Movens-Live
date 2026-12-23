"""Export the final motion interaction table for the configured model."""

import csv
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paper_table import read_events, summarize

cfg = json.loads(Path(os.environ["HFD_PORTABLE_CONFIG"]).read_text())
work = Path(cfg["work"])
target = work / "report"
target.mkdir(exist_ok=True)
result = summarize(
    read_events(work / "recovery_v2/final/hfd/scores/per_event_results.jsonl"),
    "motion",
    cfg["benchmark"],
)
result["model"] = cfg["model_name"]
(target / "paper_motion.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
with (target / "paper_motion.csv").open("w", newline="") as f:
    cols = ["task", "metric", "value", "unit", "paper_denominator", "observed", "unknown"]
    writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(result["cells"])
