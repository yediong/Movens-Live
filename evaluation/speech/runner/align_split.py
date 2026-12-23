import hashlib

import json

import math

from pathlib import Path


import unicodedata


VERSION = "fixed-asr-boundaries-and-whisper-attention-dtw-v1"


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def finite(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Non-finite or invalid evidence clock")
    return float(value)


def validate_units(text, units, segments):
    """Allow omitted whitespace only; all non-whitespace ASR must be covered."""
    if not units or not segments:
        raise ValueError("Empty units or semantic coverage")
    cursor = 0
    for unit in units:
        lo, hi = unit["char_start"], unit["char_end"]
        if type(lo) is not int or type(hi) is not int or not cursor <= lo < hi <= len(text):
            raise ValueError("Invalid unit character interval")
        if text[cursor:lo].strip() or text[lo:hi] != unit["text"]:
            raise ValueError("Units change or omit source ASR")
        cursor = hi
    if text[cursor:].strip():
        raise ValueError("Units omit ASR suffix")
    cursor = 0
    for part in segments:
        lo, hi = part["unit_start"], part["unit_end"]
        if type(lo) is not int or type(hi) is not int or lo != cursor or not lo < hi <= len(units):
            raise ValueError("Segments must continuously cover all units exactly once")
        cursor = hi
    if cursor != len(units):
        raise ValueError("Semantic coverage does not reach ASR end")


def timed_words(text, segment, duration):
    """Bind frozen word text to exact character offsets without fuzzy repair."""
    alignment = segment.get("asr_alignment") or {}
    if alignment.get("text") != text:
        raise ValueError("Frozen ASR alignment text mismatch")
    result = []
    cursor = 0
    previous_start = 0.0
    for index, word in enumerate(alignment.get("words", [])):
        token = word["text"]
        if not isinstance(token, str) or not token:
            raise ValueError("Empty frozen ASR word")
        pos = text.find(token, cursor)
        if pos < 0 or text[cursor:pos].strip():
            raise ValueError("Frozen ASR word text cannot be exactly located")
        cursor = pos + len(token)
        timestamp = word.get("timestamp")
        lo = hi = None
        if isinstance(timestamp, (list, tuple)) and len(timestamp) == 2 and None not in timestamp:
            lo, hi = map(finite, timestamp)
            if not 0 <= lo <= hi <= duration + 1 / 24000 or lo < previous_start:
                lo = hi = None
            else:
                previous_start = lo
        result.append(
            dict(
                index=index,
                text=token,
                char_start=pos,
                char_end=cursor,
                relative_start=lo,
                relative_end=hi,
                method="frozen_whisper_word_timestamps",
            )
        )
    if text[cursor:].strip() or not result:
        raise ValueError("Frozen words do not cover original ASR")
    return result


def non_acoustic(text):
    """Whitespace/Unicode punctuation only; never discard symbols or speech text."""
    return all(c.isspace() or unicodedata.category(c).startswith("P") for c in text)


def cached_boundary_evidence(text, words, character, side):
    """Map punctuation to adjacent actual words without assigning punctuation time.

    The suffix punctuation of a previous word may remain in the next semantic
    part's text. That part starts at its first actual word's frozen onset; a
    previous part removing only terminal punctuation keeps the frozen word end.
    This is text attachment, not a claim that punctuation has audible duration.
    """
    candidates = []
    for word in words:
        lo, hi = word["char_start"], word["char_end"]
        spoken = [i for i in range(lo, hi) if not non_acoustic(text[i])]
        if not spoken:
            continue
        a, b = spoken[0], spoken[-1] + 1
        value = None
        attached = ""
        if side == "start" and character <= a and non_acoustic(text[character:a]):
            value = word["relative_start"]
            attached = text[min(character, lo) : a]
        if side == "end" and character >= b and non_acoustic(text[b:character]):
            value = word["relative_end"]
            attached = text[b : max(character, hi)]
        if value is not None:
            audit = None
            if any(unicodedata.category(c).startswith("P") for c in attached):
                audit = dict(
                    boundary_side=side,
                    boundary_character=character,
                    timing_source_word_index=word["index"],
                    relative_time=value,
                    non_acoustic_text=attached,
                    timing_source="frozen_whisper_word_timestamps",
                    rule="punctuation_keeps_text_ownership_but_has_no_invented_acoustic_duration",
                )
            candidates.append((value, audit))
    return candidates[0] if len(candidates) == 1 else (None, None)


def cached_boundary(text, words, character, side):
    """A boundary inside meaningful word text has no cached timestamp."""
    return cached_boundary_evidence(text, words, character, side)[0]


def support_interval(start, end, chunks):
    """Return actual interval overlaps, gaps and onset/end point ownership."""
    excluded = [
        c
        for c in chunks
        if c.get("guaranteed_zero_pcm") and c["playback_start"] < end and c["playback_end"] > start
    ]
    support = [
        c
        for c in chunks
        if not c.get("guaranteed_zero_pcm")
        and c["playback_start"] < end
        and c["playback_end"] > start
    ]
    first = [c["chunk_idx"] for c in support if c["playback_start"] <= start < c["playback_end"]]
    last = [c["chunk_idx"] for c in support if c["playback_start"] < end <= c["playback_end"]]
    edges = sorted(
        {start, end}
        | {max(start, c["playback_start"]) for c in support}
        | {min(end, c["playback_end"]) for c in support}
    )
    gaps, overlaps = [], []
    for a, b in zip(edges, edges[1:]):
        if b <= a:
            continue
        active = [
            c["chunk_idx"] for c in support if c["playback_start"] < b and c["playback_end"] > a
        ]
        if not active:
            gaps.append([a, b])
        elif len(active) > 1:
            overlaps.append(dict(span=[a, b], chunk_indices=active))
    return dict(
        chunk_support=support,
        first_chunk_candidates=first,
        last_chunk_candidates=last,
        gaps=gaps,
        overlap_spans=overlaps,
        excluded_verified_zero_chunks=excluded,
    )


def intersections(start, end, spans):
    return [[max(start, a), min(end, b)] for a, b in spans if max(start, a) < min(end, b)]


class WhisperForcedAligner:
    """Teacher-force the existing text; derive token boundaries from attention DTW.

    Uses the existing Transformers Whisper alignment heads and DTW primitives,
    with the no-timestamps decoder row preceding the first text token. This
    follows the attention alignment construction in OpenAI's timing.find_alignment
    (https://github.com/openai/whisper/blob/main/whisper/timing.py), without its
    word-duration heuristics. Times are alignment estimates on a 20 ms grid, not
    ground truth. No generation, download, punctuation repair or interpolation.
    Multi-character tokens, missing anchors, nonpositive spans and unsupported
    audio longer than 30 s remain unresolved. Model initializes only on demand.
    """

    def __init__(self, model_path, device="cuda:0"):
        self.model_path = Path(model_path)
        self.device = device
        self.model = self.processor = None
        self.identity = None

    def _load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

        if not self.model_path.is_dir():
            raise ValueError("Cached Whisper model missing; downloads are forbidden")
        self.processor = AutoProcessor.from_pretrained(self.model_path, local_files_only=True)
        self.model = (
            AutoModelForSpeechSeq2Seq.from_pretrained(
                self.model_path,
                local_files_only=True,
                torch_dtype=torch.float32 if self.device == "cpu" else torch.float16,
                attn_implementation="eager",
            )
            .to(self.device)
            .eval()
        )
        self.identity = dict(
            model_path=str(self.model_path.resolve()),
            config_sha256=sha(self.model_path / "config.json"),
            weights_sha256=sha(self.model_path / "model.safetensors"),
            generation_config_sha256=sha(self.model_path / "generation_config.json"),
            transformers_version=__import__("transformers").__version__,
            alignment_heads=self.model.generation_config.alignment_heads,
            method="teacher_forced_cross_attention_dtw",
            time_grid_seconds=0.02,
            text_source="unchanged_frozen_ASR",
            interpolation=False,
        )

    def align(self, audio_path, text, language):
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly
        import torch
        from transformers.models.whisper.generation_whisper import (
            _median_filter,
            _dynamic_time_warping,
        )

        audio, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
        if audio.shape[1] != 1:
            raise ValueError("Forced alignment requires original mono audio")
        audio = audio[:, 0]
        if not np.isfinite(audio).all() or len(audio) / sample_rate > 30:
            return dict(
                status="unresolved", reason="invalid_audio_or_over_30_seconds_no_invented_windowing"
            )
        if sample_rate != 16000:
            factor = math.gcd(sample_rate, 16000)
            audio = resample_poly(audio, 16000 // factor, sample_rate // factor)
        self._load()
        tokenizer = self.processor.tokenizer
        tokenizer.set_prefix_tokens(
            language="chinese" if language == "zh" else "english",
            task="transcribe",
            predict_timestamps=False,
        )
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        tokens = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
        if tokenizer.decode(tokens, clean_up_tokenization_spaces=False) != text:
            return dict(status="unresolved", reason="tokenization_does_not_roundtrip_frozen_ASR")
        prefix = tokenizer.prefix_tokens
        ids = prefix + tokens + [tokenizer.eos_token_id]
        if len(ids) > self.model.config.max_target_positions:
            return dict(status="unresolved", reason="too_many_fixed_text_tokens")
        features = self.processor.feature_extractor(
            audio, sampling_rate=16000, return_tensors="pt"
        ).input_features
        features = features.to(device=self.device, dtype=self.model.dtype)
        decoder_ids = torch.tensor([ids], device=self.device)
        with torch.inference_mode():
            result = self.model(
                input_features=features,
                decoder_input_ids=decoder_ids,
                output_attentions=True,
                use_cache=False,
                return_dict=True,
            )
            heads = self.model.generation_config.alignment_heads
            weights = torch.stack(
                [result.cross_attentions[layer][0, head].float() for layer, head in heads]
            )
            frames = int(len(audio) // 160)
            weights = weights[..., : frames // 2]

            std, mean = torch.std_mean(weights, dim=-2, keepdim=True, unbiased=False)
            if not torch.isfinite(std).all() or (std == 0).any():
                return dict(status="unresolved", reason="degenerate_attention")
            weights = _median_filter((weights - mean) / std, 7)
            matrix = weights.mean(0)[len(prefix) - 1 : -1]
            text_ids, frame_ids = _dynamic_time_warping(-matrix.cpu().numpy())
            jumps = np.pad(np.diff(text_ids), (1, 0), constant_values=1).astype(bool)
            times = frame_ids[jumps] * 0.02
            logits = result.logits[0, len(prefix) - 1 : len(prefix) - 1 + len(tokens)].float()
            log_probs = (
                logits.log_softmax(-1)[
                    torch.arange(len(tokens), device=self.device),
                    torch.tensor(tokens, device=self.device),
                ]
                .cpu()
                .tolist()
            )
        if len(times) != len(tokens) + 1 or not np.isfinite(times).all():
            return dict(status="unresolved", reason="DTW_did_not_cover_all_fixed_tokens")
        units = [
            dict(
                token_index=i,
                token_id=token,
                char_start=int(offsets[i][0]),
                char_end=int(offsets[i][1]),
                relative_start=float(times[i]),
                relative_end=float(times[i + 1]),
                teacher_forced_log_probability=log_probs[i],
            )
            for i, token in enumerate(tokens)
        ]
        return dict(
            status="aligned",
            tokens=units,
            provenance=self.identity,
            acoustic_confidence_calibrated=False,
            note="DTW attention estimate only; no ASR correction or invented per-character time.",
        )


def forced_boundary(result, words, character, side):
    """Only exact token edges consistent with enclosing cached word anchors."""
    if result.get("status") != "aligned":
        return None
    tokens = result["tokens"]
    if any(t["char_start"] < character < t["char_end"] for t in tokens):
        return None
    if side == "start":
        matching = [t for t in tokens if t["char_start"] == character]
        value = min((t["relative_start"] for t in matching), default=None)
    else:
        matching = [t for t in tokens if t["char_end"] == character]
        value = max((t["relative_end"] for t in matching), default=None)
    enclosing = [w for w in words if w["char_start"] < character < w["char_end"]]
    if value is None or len(enclosing) != 1:
        return None
    w = enclosing[0]
    if w["relative_start"] is None or not w["relative_start"] <= value <= w["relative_end"]:
        return None
    return value
