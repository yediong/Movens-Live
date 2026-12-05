from functools import lru_cache
from pathlib import Path
import hashlib, json, os, struct
import numpy as np

MAGIC = b"HFDAU01\n"
HEADER = struct.Struct("<8sI")


def source_key(source_id):
    return hashlib.sha256(source_id.encode()).hexdigest()


def source_path(root, source_id):
    key = source_key(source_id)
    return Path(root) / "sources" / key[:2] / (key + ".auz")


def input_digest(features, mask):
    if hasattr(features, "numpy"):
        features = features.detach().cpu().numpy()
    if hasattr(mask, "numpy"):
        mask = mask.detach().cpu().numpy()
    h = hashlib.sha256(np.asarray(features, dtype="<f4").tobytes())
    h.update(np.asarray(mask, dtype="<i8").tobytes())
    return h.hexdigest()


@lru_cache(maxsize=4)
def read_source(path, size, mtime_ns):
    import zstandard as zstd

    with open(path, "rb") as f:
        magic, n = HEADER.unpack(f.read(HEADER.size))
        if magic != MAGIC:
            raise ValueError("Unsupported audio cache")
        meta = json.loads(f.read(n))
        data = zstd.ZstdDecompressor().decompress(f.read())
    expected = int(np.prod(meta["shape"])) * 2
    if len(data) != expected:
        raise ValueError("Truncated audio features")
    shuffled = np.frombuffer(data, np.uint8)
    raw = np.empty(len(data), np.uint8)
    half = (len(data) + 1) // 2
    raw[::2] = shuffled[:half]
    raw[1::2] = shuffled[half:]
    values = raw.view("<u2").reshape(meta["shape"])
    return (meta, values)


@lru_cache(maxsize=4)
def cache_manifest(root):
    return json.loads((Path(root) / "manifest.json").read_text())


def cache_roots(root):
    root = Path(root)
    manifest = cache_manifest(str(root))
    if "layers" in manifest:
        roots = []
        for relative in manifest["layers"]:
            path = (root / relative).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("Audio layer escapes current cache directory")
            if cache_manifest(str(path))["audio_digest"] != manifest["audio_digest"]:
                raise ValueError("Audio layer encoder mismatch")
            roots.append(path)
        if not roots:
            raise ValueError("Empty audio cache")
        return roots
    roots = [root]
    if manifest.get("base_root"):
        base = Path(manifest["base_root"])
        if cache_manifest(str(base))["audio_digest"] != manifest["audio_digest"]:
            raise ValueError("Audio patch/base encoder mismatch")
        roots.append(base)
    return roots


def attach_audio(packet, source_id, index):
    root = os.environ.get("MOVENS_PUBLISHED_AUDIO_ROOT", "")
    if not root:
        return packet
    manifest = cache_manifest(root)
    expected = os.environ.get("MOVENS_DATA_REVISION")
    if expected and manifest.get("data_revision") != expected:
        raise ValueError("Audio cache belongs to another dataset release")
    roots = cache_roots(root)
    for candidate in roots:
        path = source_path(candidate, source_id)
        if not path.is_file():
            continue
        st = path.stat()
        meta, values = read_source(str(path), st.st_size, st.st_mtime_ns)
        if meta["source_id"] != source_id:
            raise ValueError("Audio source identity mismatch")
        if "packet_indices" in meta:
            mapping = meta.setdefault(
                "_packet_map", {int(v): i for i, v in enumerate(meta["packet_indices"])}
            )
            position = mapping.get(index)
            if position is None:
                continue
        else:
            position = index
        if not 0 <= position < len(values):
            raise ValueError("Audio timeline mismatch")
        if (
            input_digest(packet["input_features"], packet["feature_attention_mask"])
            != meta["input_digests"][position]
        ):
            raise ValueError("Offline audio differs from the current microphone input")
        if values.shape[1:] != (15, 2048):
            raise ValueError("Audio token geometry mismatch")
        packet["audio_bf16_bits"] = values[position]
        return packet
    if os.environ.get("MOVENS_REQUIRE_OFFLINE_AUDIO", "1") == "1":
        raise FileNotFoundError(
            "Missing complete offline audio packet: " + source_id + "/" + str(index)
        )
    return packet


def offload_frozen_audio(model):
    import torch

    root = os.environ.get("MOVENS_PUBLISHED_AUDIO_ROOT", "")
    if not root:
        return 0
    ready = json.loads((Path(root) / "complete.json").read_text())
    if ready.get("state") != "complete":
        raise ValueError("Audio encoder offload requires a complete published cache")
    manifest = cache_manifest(root)
    expected = os.environ.get("MOVENS_DATA_REVISION")
    if expected and manifest.get("data_revision") != expected:
        raise ValueError("Audio offload release mismatch")
    tower = model.vlm_model.audio_tower
    if any((p.requires_grad for p in tower.parameters())):
        raise ValueError("Offline audio requires a frozen audio encoder")
    released = sum((p.numel() * p.element_size() for p in tower.parameters() if p.is_cuda))
    tower.to("cpu")
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    digest = hashlib.sha256()
    for key, value in sorted(tower.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.to(torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes())
    if digest.hexdigest() != manifest["audio_digest"]:
        raise ValueError("Offline cache and frozen audio encoder weights differ")
    report = os.environ.get("MOVENS_AUDIO_OFFLOAD_REPORT_DIR")
    if report:
        directory = Path(report)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / ("rank-" + os.environ.get("RANK", "0") + ".json")).write_text(
            json.dumps(
                dict(
                    released_bytes=released,
                    audio_encoder_device="cpu",
                    weight_identity_verified=True,
                )
            )
        )
    torch.cuda.empty_cache()
    return released
