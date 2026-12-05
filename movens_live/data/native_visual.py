import numpy as np
import torch


def request_frames(request):
    return np.asarray(request["frames"], dtype=np.uint8)


@torch.no_grad()
def encode_frames(qwen, processor, frames):
    visual = qwen.visual
    if any((p.requires_grad for p in visual.parameters())):
        raise ValueError("Cached/native equivalence requires a frozen visual encoder")
    visual.eval()
    weight = next(visual.parameters())
    if weight.dtype != torch.bfloat16:
        raise ValueError("Published visual caches require BF16 visual weights")
    clip = torch.from_numpy(np.array(frames, copy=True)).permute(0, 3, 1, 2)
    inputs = processor.video_processor(
        videos=[clip],
        do_sample_frames=False,
        size={"shortest_edge": 224**2, "longest_edge": 224**2},
        return_tensors="pt",
    )
    grid = inputs["video_grid_thw"]
    if grid.tolist() != [[(len(frames) + 1) // 2, 16, 16]]:
        raise ValueError("Native visual preprocessing differs from published cache geometry")
    with torch.autocast(device_type=weight.device.type, enabled=False):
        return qwen.get_video_features(
            inputs["pixel_values_videos"].to(device=weight.device, dtype=weight.dtype),
            grid.to(weight.device),
        )


def resolve_visual(qwen, packet, active=True):
    request = packet.get("native_visual")
    cached = packet.get("visual_features")
    bits = packet.get("visual_bf16_bits")
    if bits is not None:
        if request is not None or cached is not None:
            raise ValueError("Choose exactly one visual feature source")
        if (
            not isinstance(bits, np.ndarray)
            or bits.dtype != np.uint16
            or bits.ndim != 2
            or (bits.shape[1] != 2048)
        ):
            raise ValueError("Malformed offline BF16 visual packet")
        return torch.from_numpy(bits).view(torch.bfloat16)
    if request is None:
        return cached
    if cached is not None:
        raise ValueError("Choose native OR cached visual input, not both")
    if not active:
        from movens_live.models.interaction.control_tokens import storage_weight

        weight = storage_weight(qwen.model.embed_tokens)
        return weight.new_zeros(((int(request["count"]) + 1) // 2 * 64, weight.shape[-1]))
    processor = getattr(qwen, "_movens_native_visual_processor", None)
    if processor is None:
        from transformers import Qwen2_5OmniProcessor

        processor = Qwen2_5OmniProcessor.from_pretrained(
            qwen.config._name_or_path, local_files_only=True
        )
        qwen._movens_native_visual_processor = processor
    return encode_frames(qwen, processor, request_frames(request))
