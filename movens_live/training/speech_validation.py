from __future__ import annotations
import torch
from torch.nn import functional as F
from movens_live.data.speech_visual_qa_dataset import bind_speech_batch


def validation_indices(size: int, budget: int = 16) -> list[int]:
    count = min(size, budget)
    return [i * size // count for i in range(count)] if count else []


@torch.no_grad()
def evaluate_speech_semantics(
    model, dataset, accelerator, budget: int = 16, launch_config=None
) -> dict:
    totals = torch.zeros(9, device=accelerator.device, dtype=torch.float64)
    indices = validation_indices(len(dataset), budget)
    body_totals = None
    body_names = None
    for index in indices[accelerator.process_index :: accelerator.num_processes]:
        source = dataset[index]

        def observe(model, cache, packet):
            nonlocal totals
            with accelerator.autocast():
                target = torch.tensor([packet["reply_label"]], device=accelerator.device)
                logits = model.reply_logits.float()
                reply_loss = F.cross_entropy(logits, target, reduction="sum")
                qa_loss, qa_correct, qa_count = model.qa_loss(cache, [packet["answer_target"]])
            if packet["answer_target"] and float(qa_count) <= 0:
                raise RuntimeError("speech validation has answer targets but no supervised tokens")
            correct = (logits.argmax(-1) == target).double().sum()
            positive = target.eq(1).double().sum()
            totals += torch.stack(
                (
                    reply_loss,
                    target.new_tensor(1),
                    correct * positive,
                    positive,
                    correct * (1 - positive),
                    1 - positive,
                    qa_loss,
                    qa_correct,
                    qa_count,
                )
            ).double()

        cache = model.begin_source([source["source_id"]])
        for packet_index, packet in enumerate(source["speech_packets"]):
            bind_speech_batch(model, [source], [packet_index], device=accelerator.device)
            with accelerator.autocast():
                cache = model._encode_qwen_stream_input(
                    source_ids=[source["source_id"]], cache=cache, update_semantic_cache=True
                ).kv_cache
            observe(model, cache, packet)
            cache.detach()
    totals = accelerator.reduce(totals, reduction="sum")
    if totals[1] <= 0 or totals[8] <= 0:
        raise RuntimeError("speech validation cohort contains no question supervision")
    recalls = [totals[2] / totals[3]] if totals[3] > 0 else []
    if totals[5] > 0:
        recalls.append(totals[4] / totals[5])
    metrics = {
        "speech_reply_loss": float(totals[0] / totals[1]),
        "speech_reply_balanced_accuracy": float(torch.stack(recalls).mean()),
        "speech_qa_loss": float(totals[6] / totals[8]),
        "speech_qa_token_accuracy": float(totals[7] / totals[8]),
        "speech_qa_target_tokens": float(totals[8]),
    }
    return metrics
