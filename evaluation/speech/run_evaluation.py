"""Run the adopted speech-only evaluation, one resumable stage at a time."""

import argparse
import math
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
STAGES = [
    ("prepare", "prepare_observations.py", "prepare"),
    ("asr", "prepare_observations.py", "asr"),
    ("utmos", "prepare_observations.py", "utmos"),
    ("original_semantics", "judge_original_tasks.py", "semantics"),
    ("semantic", "judge_sessions.py", "semantic"),
    ("alignment", "score_tail.py", "align"),
    ("causal_review", "recheck_causal_attribution.py"),
    ("resume_completion", "judge_resume_completion.py"),
    ("original_answers", "judge_original_tasks.py", "answers"),
    ("answers", "judge_sessions.py", "answers"),
    ("aggregate", "score_tail.py", "merge"),
]
FROZEN = {
    "interaction.py": "1e0f98be0a542e2aecdbb882f2eb2cf271a8edfc979d93328f394fd52fba105f",
    "speech_quality.py": "48469926ee2651813004c68b45bf1f578025b868ca78819979fa076fc58ea356",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--stage", choices=["check", "all"] + [s[0] for s in STAGES], default="check")
    p.add_argument(
        "--api-budget-cny",
        type=float,
        help="Explicit cap for this fresh run; required on first execution",
    )
    a = p.parse_args()
    if not __debug__:
        p.error("Use Python without -O so that validation checks run.")
    if a.api_budget_cny is not None and (
        not math.isfinite(a.api_budget_cny) or a.api_budget_cny <= 0
    ):
        p.error("--api-budget-cny must be a finite, positive amount")
    os.environ["HFD_EVAL_CONFIG"] = str(a.config.resolve())
    from paths import BASE, WORK, ASSETS, GPU_LOCK
    from paths import MANIFEST, REFERENCES

    for file in (MANIFEST, REFERENCES, REFERENCES.parent / "source_groups.json"):
        if not file.is_file():
            p.error(f"Missing {file}. Check the local benchmark paths in {a.config}.")
    from prepare_observations import jobs, read, write, sha

    WORK.mkdir(parents=True, exist_ok=True)
    GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    gate = WORK / "evaluation_start_gate.json"
    if gate.exists() and read(gate).get("allow_start") is False:
        raise SystemExit("Evaluation is paused")
    for name, expected in FROZEN.items():
        if sha(BASE.parent / "hfd_bench/metrics" / name) != expected:
            p.error("Frozen metric changed: " + name)
    selected = jobs()
    for j in selected:
        path = Path(j["results"])
        status = read(path.parent / "status.json")
        assert status["state"] == "completed", (j["model"], j["id"], "inference incomplete")
        assert all(sha(path.parent / name) == h for name, h in status["output_hashes"].items())
        assert read(path)["source_video_sha256"] == j["expected_video_sha256"]
    write(
        WORK / "input_verification.json",
        dict(
            verified=True,
            model_sessions=len(selected),
            frozen_metric_hashes=FROZEN,
            config_sha256=sha(a.config),
            native_recordings_verified=True,
            updated_at=time.time(),
        ),
    )
    if a.stage == "check":
        print(json.dumps(dict(verified=True, model_sessions=len(selected))))
        return
    if a.stage != "prepare":
        required = [
            "vendor/models/whisper-large-v3/model.safetensors",
            "vendor/models/Qwen3-4B-Instruct-2507/hfd_model_lock.json",
            "vendor/seed-tts-eval/seed-tts-eval-752f4297f090c46bb1a55a1f7439e5944ddefe8d/run_wer.py",
            "vendor/models/UTMOSv2/fold0_s42_best_model.pth",
            "vendor/models/wav2vec2-base/config.json",
        ]
        for name in required:
            assert (ASSETS / name).exists(), "Missing evaluation asset: " + str(ASSETS / name)
    ledger = WORK / "api/budget.json"
    if not ledger.exists():
        if a.api_budget_cny is None:
            p.error("Specify --api-budget-cny for this run")
        (WORK / "api").mkdir(exist_ok=True)
        write(ledger, dict(prior_cost_cny=0, max_cost_cny=a.api_budget_cny, transactions={}))
        write(
            WORK / "budget_authorization.json",
            dict(cumulative_max_cost_cny=a.api_budget_cny, scope="this new evaluation only"),
        )
    elif a.api_budget_cny is not None:
        if a.api_budget_cny != read(ledger)["max_cost_cny"]:
            p.error("The budget differs from the existing ledger.")
    stages = STAGES if a.stage == "all" else [s for s in STAGES if s[0] == a.stage]
    for name, *cmd in stages:
        write(
            WORK / "pipeline_status.json", dict(state="running", stage=name, updated_at=time.time())
        )
        with (WORK / (name + ".log")).open("ab") as log:
            result = subprocess.run(
                [sys.executable, str(ROOT / cmd[0]), *cmd[1:]],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if result.returncode:
            write(
                WORK / "pipeline_status.json",
                dict(
                    state="needs_repair",
                    stage=name,
                    returncode=result.returncode,
                    updated_at=time.time(),
                ),
            )
            raise SystemExit(
                "Stage failed; cached results retained. Read " + str(WORK / (name + ".log"))
            )
        if name == "prepare":
            status = read(WORK / "prepare_status.json")
            assert not status["counts"].get("waiting"), (
                "Inference missing; no ASR/API stage started"
            )
        print(json.dumps(dict(stage=name, state="complete")), flush=True)
    write(
        WORK / "pipeline_status.json",
        dict(
            state="complete" if a.stage in ("all", "aggregate") else "stage_complete",
            stage=stages[-1][0],
            updated_at=time.time(),
        ),
    )


if __name__ == "__main__":
    main()
