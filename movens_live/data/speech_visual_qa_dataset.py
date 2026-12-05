from __future__ import annotations
from functools import lru_cache
from typing import Any
import torch


def bind_speech_batch(
    model,
    sources,
    packet_indices,
    *,
    device,
    auxiliary=False,
    positive_weight=8.0,
    padding_source=None,
) -> bool:
    if len(sources) != len(packet_indices):
        raise ValueError("speech source rows and packet indices must match")
    modes = {row.get("source_modality", "audio_action") for row in sources if row is not None}
    if not modes and padding_source is not None:
        modes = {padding_source.get("source_modality", "audio_action")}
    if len(modes) > 1:
        raise RuntimeError("Audio and speech rows entered one Qwen cache batch")
    model.speech_packets = None
    model.speech_compute_auxiliary = False
    model.speech_reply_targets = None
    model.speech_answer_targets = None
    if modes != {"speech_visual_qa"}:
        return False
    fallback = next((row for row in sources if row is not None), padding_source)
    packets, labels, answers = ([], [], [])
    for row, index in zip(sources, packet_indices):
        owner = fallback if row is None else row
        sequence = owner["speech_packets"]
        if not sequence:
            raise RuntimeError("speech source has no packets")
        if row is not None and (index is None or not 0 <= int(index) < len(sequence)):
            raise RuntimeError("speech packet index is outside the source timeline")
        packet = sequence[0 if row is None else int(index)]
        packets.append(packet)
        labels.append(int(packet["reply_label"]) if row is not None else 0)
        answers.append(str(packet["answer_target"]) if row is not None else "")
    model.speech_packets = packets
    model.speech_reply_targets = torch.tensor(labels, device=device, dtype=torch.long)
    model.speech_answer_targets = answers
    model.speech_reply_positive_weight = float(positive_weight)
    model.speech_compute_auxiliary = bool(auxiliary)
    return True


def modality_batches(batches):
    for batch in batches:
        group = []
        for source in batch["sources"]:
            if group and source.get("source_modality", "audio_action") != group[0].get(
                "source_modality", "audio_action"
            ):
                yield {**batch, "sources": group}
                group = []
            group.append(source)
        if group:
            yield {**batch, "sources": group}


@lru_cache(maxsize=256)
def _load_body(path: str) -> dict[str, Any]:
    return torch.load(path, weights_only=False, mmap=True)
