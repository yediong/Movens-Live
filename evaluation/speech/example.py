"""Read one session causally. The example emits silence and reports no scores."""

import argparse
import json
from pathlib import Path
import tempfile

from hfd_runtime.runtime import Runtime


def play(sid, output, on_packet, benchmark=Path("data/bench")):
    manifest = Path(benchmark).expanduser().resolve() / "speech/manifest.jsonl"
    with manifest.open(encoding="utf8") as source:
        rows = [json.loads(line) for line in source]
    row = next((r for r in rows if r["sample_id"] == sid), None)
    if row is None:
        raise ValueError(f"Unknown case ID {sid}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    stream = Runtime(manifest, row, output, "example", input_block_seconds=0.02)
    tick = 0
    try:
        while stream.continue_input() or tick < 30 or (tick - 30) % 20:
            end = (tick + 1) * 0.02
            audio, frame, pts = stream.input(tick * 0.02, end)
            on_packet(stream, end, audio, frame, pts)
            tick += 1
        return stream.finish()
    except BaseException:
        stream.finish(complete=False)
        raise


def listen(stream, end, audio, frame, pts):

    if pts > end + 1e-8 or len(audio) != 320:
        raise ValueError("Unexpected microphone or camera packet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", required=True)
    ap.add_argument("--benchmark", type=Path, default=Path("data/bench"))
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        result = play(args.case, Path(folder), listen, args.benchmark)
        print(result["sample_id"], result["schedule"]["observed_input_until"], "seconds of input")
