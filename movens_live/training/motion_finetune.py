from contextlib import contextmanager


def weight_listening(source):
    events = (
        source.get("disfluency_events", ())
        if source.get("interaction_mode") in {"hesitation", "pause"}
        else ()
    )
    for step in source["steps"]:
        label = int(step["control_label"])
        weight = 8.0 if label == 0 else 2.0 if label == 2 else 1.0
        if label == 0 and any(
            max(int(e["uncertainty_start_frame"]), int(e["listen_start_frame"]))
            <= int(step["semantic_frame_id"])
            < int(e["motion_start_frame"])
            for e in events
        ):
            weight = 32.0
        step["listening_weight"] = weight
    return source


@contextmanager
def motion_finetuning(enabled):
    if not enabled:
        yield
        return
    from .full_duplex import FullDuplexTrainer

    forward, resume = (
        FullDuplexTrainer._forward_stream_batch,
        FullDuplexTrainer.resume_from_checkpoint,
    )

    def weighted(self, model, source_ids, steps, *args, **kwargs):
        losses, cache = forward(self, model, source_ids, steps, *args, **kwargs)
        if self.model.training:
            losses = dict(losses)
            weights = losses["action_loss"].new_tensor(
                [step["listening_weight"] if step is not None else 1.0 for step in steps]
            )
            losses["action_loss"] = losses["action_loss"] * weights
            for name, factor in {
                "joint_velocity_loss": 2.0,
                "joint_acceleration_loss": 10.0,
                "root_continuity_loss": 2.0,
            }.items():
                losses[name] = losses[name] * factor
        return losses, cache

    def restore(self):
        result = resume(self)
        groups = self.optimizer.param_groups
        rates = [5e-7 if group.get("group_name") == "action_header" else 0.0 for group in groups]
        keep = {id(p) for group, lr in zip(groups, rates) if lr for p in group["params"]}
        if not keep:
            raise ValueError("Motion finetuning requires the action_header optimizer group")
        scheduler = getattr(self.lr_scheduler, "scheduler", self.lr_scheduler)
        scheduler.base_lrs = rates
        scheduler._last_lr = rates
        scheduler.lr_lambdas = [lambda step: 1.0 for _ in rates]
        for group, lr in zip(groups, rates):
            group.update(lr=lr, initial_lr=lr)
        original_clip = self.accelerator.clip_grad_norm_

        def clip(parameters, *args, **kwargs):
            parameters = list(parameters)
            for parameter in self.accelerator.unwrap_model(self.model).parameters():
                if id(parameter) not in keep:
                    parameter.grad = None
            return original_clip(parameters, *args, **kwargs)

        self.accelerator.clip_grad_norm_ = clip
        return result

    FullDuplexTrainer._forward_stream_batch = weighted
    FullDuplexTrainer.resume_from_checkpoint = restore
    try:
        yield
    finally:
        FullDuplexTrainer._forward_stream_batch = forward
        FullDuplexTrainer.resume_from_checkpoint = resume
