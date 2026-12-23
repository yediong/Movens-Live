"""Bounded CPU-only caches; immutable copies and file identity checks."""

from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlparse, unquote
import json
import copy


class Cache:
    def __init__(self, limit=384 * 1024**2):
        self.limit = limit
        self.data = OrderedDict()
        self.bytes = 0
        self.hits = 0
        self.misses = 0

    def size(self, x):
        if hasattr(x, "numel") and hasattr(x, "element_size"):
            return x.numel() * x.element_size()
        if isinstance(x, Mapping):
            return sum(self.size(v) for v in x.values())
        if isinstance(x, (tuple, list)):
            return sum(self.size(v) for v in x)
        return 0

    def get(self, k):
        if k not in self.data:
            self.misses += 1
            return None
        self.hits += 1
        self.data.move_to_end(k)
        return copy.deepcopy(self.data[k][0])

    def put(self, k, v):
        n = self.size(v)
        if n > self.limit:
            return
        if k in self.data:
            self.bytes -= self.data.pop(k)[1]
        while self.data and (self.bytes + n > self.limit or len(self.data) >= 16):
            self.bytes -= self.data.popitem(last=False)[1][1]
        self.data[k] = (copy.deepcopy(v), n)
        self.bytes += n

    def stats(self):
        return dict(hits=self.hits, misses=self.misses, bytes=self.bytes, entries=len(self.data))


decoded = Cache()
processed = Cache()
active = None


def install_vision():
    import qwen_vl_utils

    original = qwen_vl_utils.process_vision_info

    def reuse(messages, *args, **kwargs):
        global active
        visuals = []
        for message in messages:
            for part in message.get("content", []):
                if part.get("type") == "text":
                    continue
                if part.get("type") != "video" or not isinstance(part.get("video"), str):
                    active = None
                    return original(messages, *args, **kwargs)
                path = Path(unquote(urlparse(part["video"]).path))
                st = path.stat()
                visuals.append(
                    dict(part=part, size=st.st_size, mtime=st.st_mtime_ns, path=str(path.resolve()))
                )
        active = json.dumps(dict(visuals=visuals, args=args, kwargs=kwargs), sort_keys=True)
        value = decoded.get(active)
        if value is None:
            value = original(messages, *args, **kwargs)
            decoded.put(active, value)
        return value

    qwen_vl_utils.process_vision_info = reuse


def install_processor(processor):
    original = processor.video_processor.preprocess

    def reuse(*args, **kwargs):
        if active is None:
            return original(*args, **kwargs)
        key = (active, repr(kwargs))
        value = processed.get(key)
        if value is None:
            value = original(*args, **kwargs)
            processed.put(key, value)
        return value

    processor.video_processor.preprocess = reuse
