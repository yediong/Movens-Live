from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os
import struct
import numpy as np

_HEADER = struct.Struct("<8sQI")
_SHARDS = OrderedDict()
_SHARD_BYTES = 0
_PID = None


@lru_cache(maxsize=256)
def metadata(root, video_id):
    directory = Path(root) / "videos" / video_id[:2] / video_id
    record = json.loads((directory / "complete.json").read_text())
    if record["camera_fps"] != 5 or record["format"] != "movens_published_vision_pair_bf16":
        raise ValueError("Expected the published 5fps BF16 pair cache")
    return (directory, record)


def decode_shard(path, compression):
    if compression == "none":
        return bytearray(Path(path).read_bytes())
    import zstandard as zstd

    with Path(path).open("rb") as src:
        magic, size, block = _HEADER.unpack(src.read(_HEADER.size))
        if magic != b"HFDZS01\n":
            raise ValueError("Unsupported vision feature envelope")
        result = bytearray(size)
        out = np.frombuffer(result, dtype=np.uint8)
        with zstd.ZstdDecompressor().stream_reader(src) as stream:
            for start in range(0, size, block):
                n = min(block, size - start)
                data = bytearray(n)
                view = memoryview(data)
                done = 0
                while done < n:
                    got = stream.readinto(view[done:])
                    if not got:
                        raise ValueError("Truncated vision feature shard")
                    done += got
                a = np.frombuffer(data, dtype=np.uint8)
                half = (n + 1) // 2
                out[start : start + n : 2] = a[:half]
                out[start + 1 : start + n : 2] = a[half:]
    return result


def shard_tensors(directory, name, compression):
    global _PID, _SHARD_BYTES
    if _PID != os.getpid():
        _SHARDS.clear()
        _SHARD_BYTES = 0
        _PID = os.getpid()
    key = str(directory / name)
    if key in _SHARDS:
        _SHARDS.move_to_end(key)
        return _SHARDS[key][1]
    raw = decode_shard(key, compression)
    length = struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8 : 8 + length])
    offset = 8 + length
    tensors = {}
    for digest, record in header.items():
        if digest == "__metadata__":
            continue
        if record["dtype"] != "BF16":
            raise ValueError("Vision cache must contain BF16 tensors")
        begin, end = record["data_offsets"]
        tensors[digest] = np.frombuffer(
            raw, dtype="<u2", count=(end - begin) // 2, offset=offset + begin
        ).reshape(record["shape"])
    budget = int(os.environ.get("MOVENS_VISION_RAM_CACHE_MIB", "256")) * 2**20
    while _SHARDS and _SHARD_BYTES + len(raw) > budget:
        _, (size, _) = _SHARDS.popitem(last=False)
        _SHARD_BYTES -= size
    if len(raw) <= budget:
        _SHARDS[key] = (len(raw), tensors)
        _SHARD_BYTES += len(raw)
    return tensors


def packet_bits(root, video_id, video_sha256, indices):
    directory, meta = metadata(str(root), video_id)
    if meta["video_sha256"] != video_sha256:
        raise ValueError("Video and offline feature identity differ")
    if not indices:
        return None
    padded = tuple(indices) + ((indices[-1],) if len(indices) % 2 else ())
    shards = {r["file"]: r for r in meta["shards"]}
    result = []
    for i in range(0, len(padded), 2):
        text = video_sha256 + ":" + ",".join(map(str, padded[i : i + 2]))
        feature = meta["features"][hashlib.sha256(text.encode()).hexdigest()]
        for digest in feature["blocks"]:
            name = meta["blocks"][digest]["shard"]
            record = shards[name]
            result.append(shard_tensors(directory, name, record.get("compression", "none"))[digest])
    return np.concatenate(result, axis=0)


def offload_frozen_vision(model):
    import torch

    modules = {}
    for owner in (model, getattr(model, "qa_model", None)):
        qwen = getattr(owner, "vlm_model", None)
        if qwen is not None and getattr(qwen, "visual", None) is not None:
            modules[id(qwen.visual)] = qwen.visual
    released = 0
    for visual in modules.values():
        if any((p.requires_grad for p in visual.parameters())):
            raise ValueError("Offline vision requires a frozen visual encoder")
        released += sum((p.numel() * p.element_size() for p in visual.parameters() if p.is_cuda))
        visual.to("cpu")
    torch.cuda.empty_cache()
    return released


def input_contract():
    root = os.environ.get("MOVENS_PUBLISHED_VISION_ROOT", "")
    fps = int(os.environ.get("MOVENS_PUBLISHED_CAMERA_FPS", "5" if root else "8"))
    if fps == 8 and (not root):
        return None
    return dict(
        camera_fps=fps,
        resolution=224,
        temporal_patch=2,
        dtype="BF16",
        encoder="published_batched_pairs" if root else "native_packet",
    )
