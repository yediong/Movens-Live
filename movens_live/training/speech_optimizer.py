import torch


def prepare_qa_update(optimizer, *, has_targets):
    for group in optimizer.param_groups:
        if group.get("group_name") != "speech_qa":
            continue
        if not has_targets:
            for param in group["params"]:
                param.grad = None
            continue
        group["qa_updates"] += 1
        group["lr"] = group["qa_base_lr"] * min(
            1.0, group["qa_updates"] / max(1, group["qa_warmup_updates"])
        )


def split_gradient_parameters(optimizer):
    body, qa = ([], [])
    for group in optimizer.param_groups:
        (qa if group.get("group_name") == "speech_qa" else body).extend(group["params"])
    return (body, qa)


def clip_qa_gradients(params):
    return torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
