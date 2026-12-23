"""Resident execution of the unchanged frozen runner; cache only model/processor loading."""

import os
import sys
import json
import time
import argparse
import contextlib
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hfd_bench.motion_detection import vlm_runner as runner
from transformers import AutoProcessor, AutoModelForImageTextToText
import video_reuse

video_reuse.install_vision()
cache = {}
loads = {}


def install(cls, name):
    original = cls.from_pretrained

    def cached(_cls, *args, **kwargs):
        key = (name, repr(args), repr(sorted(kwargs.items())))
        if key not in cache:
            cache[key] = original(*args, **kwargs)
            loads[name] = loads.get(name, 0) + 1
            if name == "processor":
                video_reuse.install_processor(cache[key])
        return cache[key]

    cls.from_pretrained = classmethod(cached)


install(AutoProcessor, "processor")
install(AutoModelForImageTextToText, "model")

for line in sys.stdin:
    started = time.monotonic()
    try:
        request = json.loads(line)
        if request.get("stop"):
            break
        with contextlib.redirect_stdout(sys.stderr):
            runner.run(
                argparse.Namespace(
                    output=request["work"],
                    model="Qwen3.5-4B",
                    num_shards=1,
                    shard_index=0,
                    limit=None,
                    device=os.environ.get("HFD_QWEN_DEVICE", "cuda:0"),
                    seed=1729,
                    max_new_tokens=512,
                )
            )
        result = dict(
            ok=True,
            seconds=time.monotonic() - started,
            loads=loads,
            pid=os.getpid(),
            video_cache=dict(
                decoded=video_reuse.decoded.stats(), processed=video_reuse.processed.stats()
            ),
        )
    except Exception as exc:
        import traceback

        traceback.print_exc(file=sys.stderr)
        result = dict(ok=False, error=repr(exc), seconds=time.monotonic() - started)
    print(json.dumps(result), flush=True)
