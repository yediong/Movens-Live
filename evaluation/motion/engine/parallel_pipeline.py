"""Bounded session pipeline: CPU/postprocessing overlap, one serialized resident GPU, async archive/scoring."""

import os
import time
import threading
import shutil
import traceback
import json
import fcntl
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import pipeline as p
from batch_store import Store
from resident_client import Resident

WORKERS = int(os.environ.get("HFD_SESSION_WORKERS", "3"))


def main():
    sessions = p.h.lines(p.h.ROOT / "gt_inputs.jsonl")
    kin, scales, bank = p.initialize()
    store = Store(p.R, os.environ["HFD_BATCH_ARCHIVE"])

    p._RESIDENT = Resident(p.CODE, p.R)
    kin_lock = threading.Lock()

    def one(model, s):
        start = time.monotonic()
        with kin_lock:
            result = p.recognize(model, s, kin, scales, bank)
        prepared = time.monotonic()
        result = p.hybrid(model, s, result)
        hybrid = time.monotonic()
        forced = p.forced(model, s, result, scales)
        p.write(
            p.R / model / "sessions" / s["id"] / "timing.json",
            dict(
                seconds=time.monotonic() - start,
                recognize_seconds=prepared - start,
                hybrid_seconds=hybrid - prepared,
                forced_seconds=time.monotonic() - hybrid,
                resident_qwen=True,
                parallel_workers=WORKERS,
            ),
        )
        print(
            "SESSION parallel",
            model,
            s["id"],
            "unknown_seconds",
            result["uncertainty"]["unknown_seconds"],
            "technical_unknown",
            len(forced["technical_unknown"]),
            flush=True,
        )
        return s["id"]

    def score(model):
        dest = store.dest / model
        indices = list(dest.glob("batch-*.json"))
        committed = {sid for f in indices for sid in json.loads(f.read_text())["sessions"]}
        if committed != {s["id"] for s in sessions}:
            return
        with (p.R / (model + ".score.lock")).open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (
                (dest / "scores.tar").exists()
                and (dest / "summary.json").exists()
                and json.loads((dest / "summary.json").read_text())["forced"]["sessions"] == 1024
            ):
                return

            p.score(model, sessions)
            store.publish_scores(model)

    p.write(
        p.R / ("parallel_policy_gpu" + os.environ.get("HFD_GPU_ID", "0") + ".json"),
        dict(
            session_workers=WORKERS,
            gpu_workers=1,
            gpu_call_serialized=True,
            feature_workers=1,
            archive_workers=1,
            score_workers=1,
            batch_size=32,
            max_pending_archives=1,
            sampling_and_scoring_unchanged=True,
        ),
    )
    with (
        ThreadPoolExecutor(max_workers=WORKERS) as cpu,
        ThreadPoolExecutor(max_workers=1) as disk,
        ThreadPoolExecutor(max_workers=1) as scoring,
    ):
        archive = None
        score_jobs = []
        selected = os.environ.get("HFD_MODELS", ",".join(p.SOURCES)).split(",")
        assert all(m in p.SOURCES for m in selected)
        for model in selected:
            completed = sum(store.completed(model, s["id"]) for s in sessions)
            batches = range(32)
            if os.environ.get("HFD_BATCHES"):
                low, high = map(int, os.environ["HFD_BATCHES"].split(":"))
                assert 0 <= low < high <= 32
                batches = range(low, high)
            for batch in batches:
                subset = sessions[batch * 32 : (batch + 1) * 32]
                todo = [s for s in subset if not store.completed(model, s["id"])]
                if not todo:
                    continue
                if shutil.disk_usage(p.R).free < 2 * 1024**3:
                    raise RuntimeError("Local disk reserve reached; committed archives preserved")
                iterator = iter(todo)
                pending = {}

                def fill():
                    while len(pending) < WORKERS:
                        try:
                            s = next(iterator)
                        except StopIteration:
                            break
                        pending[cpu.submit(one, model, s)] = s["id"]

                fill()
                while pending:
                    p.state(
                        stage="parallel_evaluation",
                        phase="full",
                        model=model,
                        completed=completed,
                        total=len(sessions),
                        active_sessions=list(pending.values()),
                        session_workers=WORKERS,
                        gpu_workers=1,
                    )
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for f in done:
                        f.result()
                        pending.pop(f)
                        completed += 1
                    fill()
                if archive is not None:
                    archive.result()
                archive = disk.submit(store.commit, model, batch, subset)
            if archive is not None:
                archive.result()
                archive = None
            score_jobs.append(scoring.submit(score, model))
        for job in score_jobs:
            job.result()
    p._RESIDENT.close()
    p.state(stage="complete", full=True, parallel_workers=WORKERS)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        p.state(stage="failed", reason=repr(e), traceback=traceback.format_exc())
        raise
