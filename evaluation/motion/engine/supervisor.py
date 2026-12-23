"""One resident Qwen per selected GPU, disjoint 32-session batches, then recovery and reports."""

from pathlib import Path
import os
import sys
import time
import subprocess
import argparse
import fcntl
import adapter as h
from batch_store import atomic

C = Path(__file__).resolve().parent
W = Path(h.CONFIG["work"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--session-workers", type=int, default=3)
    a = ap.parse_args()
    gpus = a.gpus.split(",")
    assert len(set(gpus)) == len(gpus) and 1 <= len(gpus) <= 32 and a.session_workers >= 1
    lock = (W / "evaluation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sessions = h.lines(h.ROOT / "gt_inputs.jsonl")
    assert len(sessions) == 1024
    for s in sessions:
        d = Path(h.CONFIG["predictions"]) / "sessions" / s["id"]
        r = h.read(d / "complete.json")
        assert r["full_stream"] and h.sha(d / "prediction_qpos.npz") == r["prediction_sha256"]

    def state(stage, **kw):
        atomic(
            W / "queue_status.json",
            dict(stage=stage, supervisor_pid=os.getpid(), updated=time.time(), **kw),
        )

    processes = {}
    for i, gpu in enumerate(gpus):
        lo = i * 32 // len(gpus)
        hi = (i + 1) * 32 // len(gpus)
        env = dict(
            os.environ,
            HFD_GPU_ID=gpu,
            CUDA_VISIBLE_DEVICES=gpu,
            HFD_MODELS="hfd",
            HFD_BATCHES=f"{lo}:{hi}",
            HFD_SESSION_WORKERS=str(a.session_workers),
        )
        with (W / f"evaluation_gpu{gpu}.log").open("a") as log:
            processes[gpu] = subprocess.Popen(
                [sys.executable, "-u", str(C / "parallel_pipeline.py")],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    while True:
        codes = {g: p.poll() for g, p in processes.items()}
        if all(c is not None for c in codes.values()):
            break
        state(
            "evaluation" if all(c in (None, 0) for c in codes.values()) else "partial_failure",
            worker_pids={g: p.pid for g, p in processes.items()},
            exit_codes=codes,
        )
        time.sleep(10)
    if any(c != 0 for c in codes.values()):
        state("failed", phase="evaluation", exit_codes=codes)
        raise SystemExit(1)
    env = dict(os.environ, HFD_GPU_ID=gpus[0], CUDA_VISIBLE_DEVICES=gpus[0])
    for mode in ("offline", "final"):
        state("recovery_" + mode)
        with (W / f"recovery_{mode}.log").open("a") as log:
            code = subprocess.call(
                [
                    sys.executable,
                    "-u",
                    str(C / "recover_unknown.py"),
                    "--models",
                    "hfd",
                    "--mode",
                    mode,
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if code:
            state("failed", phase="recovery_" + mode, exit_code=code)
            raise SystemExit(code)
    state("reporting")
    subprocess.run([sys.executable, str(C / "export_paper.py")], env=env, check=True)
    subprocess.run([sys.executable, str(C / "export_boundaries.py")], env=env, check=True)
    state("complete", sessions=1024)


if __name__ == "__main__":
    main()
