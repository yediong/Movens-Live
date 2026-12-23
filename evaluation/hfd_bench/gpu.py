from pathlib import Path

import json
import subprocess


def gpu_admission(device, minimum_free_gib=28, pause_manifest=None):
    """Do not race the existing variable-VRAM training job for the same GPU."""
    p = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    )
    rows = [line.split(",") for line in p.stdout.strip().splitlines()]
    selected = next(r for r in rows if int(r[0]) == int(device))
    uuid = selected[1].strip()
    free = float(selected[2]) / 1024
    processes = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    occupants = [l for l in processes.splitlines() if l.split(",")[0].strip() == uuid]
    allowed = set()
    if pause_manifest:
        saved = json.loads(Path(pause_manifest).read_text())
        if not saved.get("benchmark_authorized"):
            raise ValueError("Training pause was not authorized")
        if saved["boot_id"] != Path("/proc/sys/kernel/random/boot_id").read_text().strip():
            raise ValueError("Pause belongs to another boot")
        for rank in saved["ranks"]:
            status = Path(f"/proc/{rank['pid']}/status").read_text()
            stat = Path(f"/proc/{rank['pid']}/stat").read_text().rsplit(")", 1)[1].split()
            if str(stat[19]) != str(rank["start_ticks"]) or "State:\tT" not in status:
                raise RuntimeError("Original training rank is no longer safely paused")
        allowed = {str(v["pid"]) for v in saved.get("gpu_baseline", []) if v["gpu_uuid"] == uuid}
    unexpected = [line for line in occupants if line.split(",")[1].strip() not in allowed]
    return dict(
        admitted=free >= minimum_free_gib and not unexpected,
        device=int(device),
        free_gib=free,
        compute_processes=occupants,
        authorized_paused_training_contexts=sorted(allowed),
        unexpected_contexts=unexpected,
        reason="GPU must be idle; existing long training is never interrupted by this adapter",
    )
