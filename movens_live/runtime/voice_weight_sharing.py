import torch


def share_identical_voice_weights(native_thinker, perception):
    candidates = []
    qa = getattr(perception, "qa_model", None)
    for owner in (qa, perception):
        backbone = getattr(owner, "vlm_model", None) if owner is not None else None
        if backbone is not None:
            candidates.append(
                {name.replace(".base_layer.", "."): p for name, p in backbone.named_parameters()}
            )
    shared = 0
    for name, target in native_thinker.named_parameters():
        for source in candidates:
            value = source.get(name)
            if value is None or value.shape != target.shape or value.dtype != target.dtype:
                continue
            if not torch.equal(target.detach().cpu(), value.detach().cpu()):
                continue
            target.data = value.detach()
            shared += target.numel() * target.element_size()
            break
    return shared
