from pathlib import Path
import os
import json
import time
import subprocess
import atexit
import threading


class Resident:
    def __init__(self, code, work):
        self.lock = threading.Lock()
        self.work = Path(work)
        suffix = (
            "" if os.environ.get("HFD_GPU_ID", "0") == "0" else "_gpu" + os.environ["HFD_GPU_ID"]
        )
        self.log = (self.work / ("resident_qwen" + suffix + ".log")).open("a")
        self.timing = self.work / ("qwen_calls" + suffix + ".jsonl")
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=os.environ.get("HFD_GPU_ID", "0"),
            HF_HUB_OFFLINE="1",
            HFD_VLM_GPU_LIMIT_GIB=os.environ.get("HFD_VLM_GPU_LIMIT_GIB", "28"),
        )
        self.p = subprocess.Popen(
            [os.environ["HFD_QWEN_PYTHON"], "-u", str(Path(code) / "resident_qwen.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
            env=env,
        )
        atexit.register(self.close)

    def call(self, work):
        queued = time.monotonic()
        with self.lock:
            return self._call(work, time.monotonic() - queued)

    def _call(self, work, queue_seconds):
        start = time.monotonic()
        self.p.stdin.write(json.dumps(dict(work=str(work))) + "\n")
        self.p.stdin.flush()
        response = self.p.stdout.readline()
        if not response:
            raise RuntimeError(f"Resident Qwen exited: {self.p.poll()}; inspect {self.log.name}")
        result = json.loads(response)
        with self.timing.open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        work=str(work),
                        queue_seconds=queue_seconds,
                        wall_seconds=time.monotonic() - start,
                        **result,
                    )
                )
                + "\n"
            )
        if not result["ok"]:
            raise RuntimeError(result["error"])
        return result

    def close(self):
        if self.p.poll() is None:
            try:
                self.p.stdin.write('{"stop":true}\n')
                self.p.stdin.flush()
                self.p.wait(timeout=15)
            except Exception:
                self.p.terminate()
        self.log.close()
