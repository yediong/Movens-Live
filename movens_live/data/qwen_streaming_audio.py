from __future__ import annotations
import math
from typing import Any
import numpy as np
import torch
from .full_duplex_audio_contract import AUDIO_COMMAND_STREAMING_PROMPT

OMNI_DEFAULT_SYSTEM_PROMPT = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."
LATEST_INSTRUCTION_AUX_QUERY = "\nTranscribe only the most recent spoken robot action instruction exactly.\n<|im_end|>\n<|im_start|>assistant\n"
INSTRUCTION_RECENCY_SLOT_NAMES = ("latest", "previous", "first")
INSTRUCTION_RECENCY_SLOT_IDS = {
    name: index for index, name in enumerate(INSTRUCTION_RECENCY_SLOT_NAMES)
}
INSTRUCTION_RECENCY_AUX_QUERIES = {
    "latest": LATEST_INSTRUCTION_AUX_QUERY,
    "previous": "\nTranscribe only the spoken robot action instruction immediately before the most recent one exactly.\n<|im_end|>\n<|im_start|>assistant\n",
    "first": "\nTranscribe only the first spoken robot action instruction in this stream exactly.\n<|im_end|>\n<|im_start|>assistant\n",
}


def streaming_source_prefix_text() -> str:
    return f"<|im_start|>system\n{OMNI_DEFAULT_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{AUDIO_COMMAND_STREAMING_PROMPT}\nLive audio stream:\n"


def qwen_audio_output_lengths(feature_attention_mask: torch.Tensor) -> torch.Tensor:
    if feature_attention_mask.ndim != 2:
        raise ValueError(
            f"feature_attention_mask must have shape (B,T), got {tuple(feature_attention_mask.shape)}"
        )
    input_lengths = (feature_attention_mask.to(dtype=torch.long).sum(dim=-1) - 1) // 2 + 1
    return (input_lengths - 2) // 2 + 1


def _special_token_id(tokenizer: Any, attribute: str, token: str) -> int:
    value = getattr(tokenizer, attribute, None)
    if value is None:
        value = tokenizer.convert_tokens_to_ids(token)
    value = int(value)
    if value < 0:
        raise ValueError(f"Tokenizer does not define {token}")
    return value


def prepare_qwen_streaming_audio_window(
    processor: Any,
    waveform: np.ndarray | torch.Tensor,
    *,
    first_window: bool,
    sampling_rate: int = 16000,
) -> dict[str, torch.Tensor]:
    values = (
        waveform.detach().cpu().numpy()
        if isinstance(waveform, torch.Tensor)
        else np.asarray(waveform)
    )
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.size <= 0 or not np.isfinite(values).all():
        raise ValueError("Streaming audio must be a finite non-empty waveform")
    feature_extractor = processor.feature_extractor
    hop_length = int(feature_extractor.hop_length)
    right_context = int(feature_extractor.n_fft)
    max_length = int(math.ceil((int(values.size) + right_context) / hop_length) * hop_length)
    max_length = min(max_length, int(feature_extractor.n_samples))
    audio_inputs = feature_extractor(
        [values],
        sampling_rate=int(sampling_rate),
        padding="max_length",
        max_length=max_length,
        return_attention_mask=True,
        return_tensors="pt",
    )
    input_features = audio_inputs["input_features"].to(dtype=torch.float32)
    feature_attention_mask = audio_inputs["attention_mask"].to(dtype=torch.long)
    audio_tokens = int(qwen_audio_output_lengths(feature_attention_mask)[0].item())
    if audio_tokens <= 0:
        raise RuntimeError(f"Qwen produced no audio placeholders for {values.size} samples")
    tokenizer = processor.tokenizer
    prefix_ids = (
        tokenizer.encode(streaming_source_prefix_text(), add_special_tokens=False)
        if first_window
        else []
    )
    audio_bos = _special_token_id(tokenizer, "audio_bos_token_id", "<|audio_bos|>")
    audio_token = _special_token_id(tokenizer, "audio_token_id", "<|AUDIO|>")
    audio_eos = _special_token_id(tokenizer, "audio_eos_token_id", "<|audio_eos|>")
    input_ids = torch.tensor(
        [*prefix_ids, audio_bos, *[audio_token] * audio_tokens, audio_eos], dtype=torch.long
    )
    return {
        "stream_input_ids": input_ids,
        "stream_attention_mask": torch.ones_like(input_ids),
        "stream_input_features": input_features[0].contiguous(),
        "stream_feature_attention_mask": feature_attention_mask[0].contiguous(),
    }


def detach_transformers_cache_(cache: Any) -> Any:
    if cache is None:
        return None
    layers = getattr(cache, "layers", None)
    if layers is None:
        raise TypeError(
            f"Movens-Live expects a Transformers Cache with a layers attribute, got {type(cache).__name__}"
        )
    for layer in layers:
        if not bool(getattr(layer, "is_initialized", False)):
            continue
        layer.keys = layer.keys.detach()
        layer.values = layer.values.detach()
    return cache


def continuous_audio_production_identity(*args, **kwargs):
    return {"format": "movens_prepared_sessions_v1"}


def movens_train_infer_contract(**kwargs):
    return {"format": "movens_live_v1"}
