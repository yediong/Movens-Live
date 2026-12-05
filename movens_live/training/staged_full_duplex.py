from __future__ import annotations
import hashlib
import math
import time
from collections import OrderedDict
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn.functional as F
from movens_live.models.relative_instruction_memory import relative_instruction_query
from movens_live.training.stage2_replay import (
    single_pass_enabled,
    allocate_quotas,
    unique_replay_order,
    cpu_lookahead,
    pack_frozen_audio,
    pin_tensors,
    to_device,
    stage2_flow_batch,
)


def stage_recipe(cfg):
    stage = int(getattr(cfg, "stage", 0))
    if stage == 0:
        return {}
    recipe = {"stage": stage, "version": 1}
    if stage == 2:
        recipe.update(
            source_pool=int(cfg.stage2_source_batch_size),
            motion_fraction=float(cfg.stage2_motion_fraction),
            transition_fraction=float(cfg.stage2_transition_fraction),
        )
        if single_pass_enabled(cfg):
            recipe.update(version=2, sampling="single_pass", source_rng="index_seed_v1")
    return recipe


def validate_resume_recipe(manifest, cfg):
    if manifest.get("stage_recipe", {}) != stage_recipe(cfg):
        raise ValueError(
            "Full-state resume cannot change stage or stage-2 sampling. For stage 1 -> 2 use stage1_checkpoint (fresh optimizer)."
        )


def semantic_steps_with_audio_bounds(source, *, semantic_only=True):
    starts = source.get("turn_speech_start_frames", ())
    result = []
    for step in source["steps"]:
        if semantic_only and (not bool(step["update_semantic_cache"])):
            continue
        turn = int(step.get("turn_index", 0))
        if (
            bool(step["update_semantic_cache"])
            and bool(step.get("latest_instruction_target_mask", False))
            and (len(starts) > 0)
        ):
            if not 0 <= turn < len(starts):
                raise RuntimeError("Instruction target has no matching source speech start")
            step = dict(step, instruction_audio_start_window=int(starts[turn]) // 20)
        result.append(step)
    return result


def pack_relative_targets(trainer, steps, *, older: bool):
    histories = getattr(trainer, "_relative_instruction_histories", None)
    if histories is None:
        histories = trainer._relative_instruction_histories = OrderedDict()
    rows, labels, lags = ([], [], [])
    for step in steps:
        target, lag = ("", 1)
        if step is not None:
            key = str(step["source_id"])
            index = int(step.get("semantic_window_index", int(step["semantic_frame_id"]) // 20))
            if index == 0 and (not older):
                histories.pop(key, None)
            history = histories.setdefault(key, [])
            histories.move_to_end(key)
            if bool(step.get("latest_instruction_target_mask", False)):
                if not bool(step.get("update_semantic_cache", False)):
                    raise RuntimeError("Relative text targets require an actual Qwen update")
                if not history or history[-1][0] != index:
                    start = int(
                        step.get("instruction_audio_start_window", history[-1][0] if history else 0)
                    )
                    if not 0 <= start <= index:
                        raise ValueError("Instruction audio must start before its completion query")
                    history.append((index, start, str(step["latest_instruction_text"])))
                keep = int(round(trainer.model_cfg.qwen_memory_window_seconds / 0.4))
                cutoff = index - keep + 1
                candidates = [
                    (len(history) - i, item[2])
                    for i, item in enumerate(history)
                    if item[1] >= cutoff and (not older or i < len(history) - 1)
                ]
                if older and candidates:
                    digest = hashlib.sha256(
                        f"{trainer.cfg.seed}:{key}:{index}:memory".encode()
                    ).digest()
                    lag, target = candidates[int.from_bytes(digest[:8], "little") % len(candidates)]
                elif not older and history[-1][1] >= cutoff:
                    target = history[-1][2]
            while len(histories) > 4096:
                histories.popitem(last=False)
        if target:
            query = trainer.tokenizer.encode(
                relative_instruction_query(lag), add_special_tokens=False
            )
            answer = trainer.tokenizer.encode(target, add_special_tokens=False)
            if not answer:
                raise RuntimeError("Empty relative-instruction answer")
            answer = [*answer, int(trainer.tokenizer.eos_token_id)]
            rows.append([*query, *answer])
            labels.append([-100] * len(query) + answer)
        else:
            rows.append([])
            labels.append([])
        lags.append(lag)
    length = max(map(len, rows), default=0)
    if not length:
        return None
    ids = torch.full(
        (len(rows), length),
        int(trainer.tokenizer.pad_token_id),
        device=trainer.device,
        dtype=torch.long,
    )
    mask = torch.zeros_like(ids)
    targets = torch.full_like(ids, -100)
    for i, row in enumerate(rows):
        if row:
            ids[i, : len(row)] = torch.tensor(row, device=ids.device)
            mask[i, : len(row)] = 1
            targets[i, : len(row)] = torch.tensor(labels[i], device=ids.device)
    return (ids, mask, targets, torch.tensor(lags, device=ids.device))


def configure_stage(trainer):
    model, cfg = (trainer.model, trainer.train_cfg)
    stage = int(cfg.stage)
    model.training_stage = stage
    if trainer.model_cfg.qwen_trainable_master_fp32:
        for p in model.vlm_model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    if stage == 0:
        return
    if stage == 1:
        for name, p in model.named_parameters():
            p.requires_grad_(
                p.requires_grad
                and name.startswith(
                    ("vlm_model.", "control_head.", "instruction_recency_embedding.")
                )
            )
    else:
        for name, p in model.named_parameters():
            p.requires_grad_(
                not name.startswith(
                    ("vlm_model.", "control_head.", "instruction_recency_embedding.")
                )
            )
        model.configure_streaming_qwen_train_mode(trainable_last_layers=0, train_final_norm=False)
        if cfg.stage1_checkpoint and (not cfg.resume_from_checkpoint):
            import json
            from safetensors.torch import load_file

            path = Path(cfg.stage1_checkpoint).expanduser().resolve()
            marker = json.loads((path / "full_duplex_source_boundary.json").read_text())
            if marker.get("training_stage") != 1:
                raise ValueError(
                    "Stage 2 initialization must use a stage-1 checkpoint, not a joint/action checkpoint"
                )
            manifest = json.loads((path / "movens_fused_delta_manifest.json").read_text())
            saved, active = (
                dict(manifest["contract"]),
                dict(trainer._movens_checkpoint_contract()),
            )
            for key in ("train_microbatch_per_gpu", "effective_sources_per_gpu"):
                saved.pop(key, None)
                active.pop(key, None)
            if saved != active:
                differing = sorted(
                    (k for k in saved.keys() | active.keys() if saved.get(k) != active.get(k))
                )
                raise ValueError(f"Stage-1/2 contracts differ beyond batch/stage: {differing}")
            state = load_file(str(path / "model.safetensors"))
            expected = trainer._movens_delta_keys(model)
            if set(state) != expected:
                raise ValueError("Stage 1 delta keys differ from stage 2 model")
            model.load_state_dict(state, strict=False)
        elif not cfg.resume_from_checkpoint:
            raise ValueError("Fresh stage 2 requires stage1_checkpoint")


def action_stratum(step) -> int:
    labels = torch.as_tensor(step["action_control_labels"])
    if (
        int(step.get("step_index", 0)) == 0
        or bool(step.get("control_transition", False))
        or bool((labels != labels[0]).any())
    ):
        return 1
    return 0 if int(step["control_label"]) == 1 else 2


def sample_replay_indices(groups, count, generator, motion=0.7, transition=0.2):
    weights = torch.tensor([motion, transition, 1 - motion - transition], dtype=torch.float64)
    weights *= torch.tensor([bool(g) for g in groups])
    if weights.sum() <= 0:
        raise ValueError("Empty action replay pool")
    kinds = torch.multinomial(weights, count, replacement=True, generator=generator)
    indices = []
    for k in kinds.tolist():
        choices = groups[k]
        indices.append(choices[int(torch.randint(len(choices), (), generator=generator))])
    return (indices, kinds)


def _reduce(value, trainer):
    result = value.detach().clone()
    if trainer.accelerator.num_processes > 1:
        dist.all_reduce(result)
    return result


def _optimize(trainer, objective):
    from movens_live.training.full_duplex import average_full_duplex_gradients

    trainer.accelerator.backward(objective)
    average_full_duplex_gradients(
        trainer.model.parameters(),
        world_size=trainer.accelerator.num_processes,
        bucket_cap_mb=256.0,
    )
    params = [p for p in trainer.model.parameters() if p.requires_grad]
    limit = trainer.train_cfg.max_grad_norm
    grad = (
        trainer.accelerator.clip_grad_norm_(params, limit)
        if limit is not None
        else trainer.get_total_grad_norm(params)
    )
    if not bool(torch.isfinite(torch.as_tensor(grad))):
        raise FloatingPointError("Non-finite staged-training gradient; optimizer was not advanced")
    trainer.optimizer.step()
    trainer.lr_scheduler.step()
    trainer.optimizer.zero_grad(set_to_none=True)
    return float(grad)


def _finish(trainer, *, complete, reason):
    trainer._at_source_group_boundary = True
    trainer._last_source_group_complete = bool(complete)
    trainer._last_cache_state = "empty_source_boundary"
    trainer._last_boundary_reason = reason
    trainer.accelerator.unwrap_model(trainer.model)._latest_reusable_condition = None
    trainer._last_forward_condition = None
    trainer._relative_instruction_histories = OrderedDict()


def _performance_metrics(trainer, metrics, *, started, active_windows, setup_seconds=0.0):
    elapsed = time.perf_counter() - started + setup_seconds
    metrics.update(
        source_step_seconds=elapsed,
        active_windows_per_second=active_windows / max(elapsed, 1e-09),
        max_gpu_memory_gb=torch.cuda.max_memory_allocated(trainer.device) / 2**30,
    )
    for group in trainer.optimizer.param_groups:
        name = {
            "action_header": "lr_act",
            "control_head": "lr_control",
            "vlm_model": "lr_qwen",
        }.get(group.get("group_name"))
        if name:
            metrics[name] = float(group["lr"])


def _stop_weights(trainer, sources, semantic_steps):
    from movens_live.training.full_duplex import (
        _stop_control_supervision_weights,
        _stop_control_release_weights,
    )

    rows, events, releases = ([], 0, 0)
    for source, steps in zip(sources, semantic_steps):
        enter, stay, count = _stop_control_supervision_weights(source, steps)
        release, count_release = _stop_control_release_weights(source, steps)
        rows.append((enter, stay, release))
        events += count
        releases += count_release
    counts = _reduce(
        torch.tensor([events, releases], device=trainer.device, dtype=torch.float32), trainer
    )
    return (rows, counts)


def _iter_control_stage(trainer, sources, *, budget):
    cfg, world = (trainer.train_cfg, int(trainer.accelerator.num_processes))
    from movens_live.training.full_duplex import build_dynamic_source_slot_plan

    capacity = trainer._source_batch_size()
    plan = build_dynamic_source_slot_plan(
        sources,
        slot_count=capacity,
        semantic_cadence=20,
        max_context_tokens=0,
        context_reserve_tokens=0,
    )
    positions = [0] * capacity
    bound = [assignments[0].source_index for assignments in plan.assignments_by_slot]
    ids = [str(sources[i]["source_id"]) for i in bound]
    sequence = [semantic_steps_with_audio_bounds(s) for s in sources]
    total_steps = trainer._global_max_stream_steps(math.ceil(plan.dense_steps / 20))
    limit = min(total_steps, budget) if budget is not None else total_steps
    if trainer.accelerator.is_main_process:
        print(
            f"[stage1] source_pool={len(sources)} slots={capacity} semantic_updates={total_steps} budget={limit}",
            flush=True,
        )
    stop, event_counts = _stop_weights(trainer, sources, sequence)
    model = trainer.accelerator.unwrap_model(trainer.model)
    cache = model.begin_source(ids)
    for index in range(limit):
        started = time.perf_counter()
        row_offsets, reset = ([], [])
        for row, assignments in enumerate(plan.assignments_by_slot):
            position = positions[row]
            if (
                position + 1 < len(assignments)
                and assignments[position + 1].start_step <= index * 20
            ):
                if cache.logical_window_counts[row] != len(sequence[bound[row]]):
                    raise RuntimeError("Stage 1 recycled an incomplete source KV")
                positions[row] = position = position + 1
                bound[row] = assignments[position].source_index
                ids[row] = str(sources[bound[row]]["source_id"])
                reset.append(True)
            else:
                reset.append(False)
            assignment = assignments[position]
            row_offsets.append(
                (assignment.source_index, (index * 20 - assignment.start_step) // 20)
                if assignment.start_step <= index * 20 < assignment.end_step
                else None
            )
        if any(reset):
            cache.rebind_rows(ids, reset)
        steps = [
            sequence[where[0]][where[1]] if where is not None else None for where in row_offsets
        ]
        active = torch.tensor(
            [s is not None for s in steps], device=trainer.device, dtype=torch.float32
        )
        trainer.optimizer.zero_grad(set_to_none=True)
        with trainer.accelerator.no_sync(trainer.model):
            if active.any():
                with trainer.accelerator.autocast():
                    losses, cache = trainer._forward_stream_batch(
                        trainer.model, ids, steps, cache, trainer.flow_random_sampler
                    )
                    objective = (
                        (losses["control_loss"] * active).sum() * cfg.control_loss_weight / capacity
                    )
                    event_losses = []
                    for slot, weight in enumerate(
                        (
                            cfg.stop_enter_loss_weight,
                            cfg.stop_stay_loss_weight,
                            cfg.stop_release_loss_weight,
                        )
                    ):
                        factors = active.new_tensor(
                            [
                                stop[where[0]][slot][where[1]] if where is not None else 0.0
                                for where in row_offsets
                            ]
                        )
                        term = (
                            losses["control_no_motion_loss"]
                            if slot == 1 and cfg.stop_release_loss_weight > 0
                            else losses["control_loss"]
                        )
                        event_loss = (term * factors * active).sum()
                        event_losses.append(event_loss)
                        denom = event_counts[int(slot == 2)].clamp_min(1.0)
                        objective = objective + float(weight) * world * event_loss / denom
                    auxiliary = []
                    for key, weight in (
                        ("latest_instruction", cfg.latest_instruction_loss_weight),
                        ("instruction_memory", cfg.instruction_memory_loss_weight),
                    ):
                        loss_sum = (losses[key + "_loss"] * active).sum()
                        count = (losses[key + "_token_count"] * active).sum()
                        correct = (losses[key + "_token_correct"] * active).sum()
                        auxiliary.extend((loss_sum.detach(), correct.detach(), count.detach()))
                    stats = torch.stack(
                        [
                            (losses["control_loss"] * active).sum().detach(),
                            (losses["control_correct"] * active).sum().detach(),
                            active.sum(),
                            *auxiliary,
                            *[
                                (
                                    losses["control_correct"]
                                    * active
                                    * losses["control_labels"].eq(k)
                                )
                                .sum()
                                .detach()
                                for k in range(3)
                            ],
                            *[(active * losses["control_labels"].eq(k)).sum() for k in range(3)],
                        ]
                    )
            else:
                objective = sum(
                    (p.reshape(-1)[0] * 0.0 for p in model.parameters() if p.requires_grad)
                )
                stats = torch.zeros(15, device=trainer.device)
                auxiliary = [objective * 0.0] * 6
            global_stats = _reduce(stats, trainer)
            for j, weight in enumerate(
                (cfg.latest_instruction_loss_weight, cfg.instruction_memory_loss_weight)
            ):
                if active.any():
                    key = ("latest_instruction", "instruction_memory")[j]
                    objective = objective + float(weight) * world * (
                        losses[key + "_loss"] * active
                    ).sum() / global_stats[5 + 3 * j].clamp_min(1.0)
            grad = _optimize(trainer, objective)
        cache.detach()
        model._latest_reusable_condition = None
        trainer._last_forward_condition = None
        metrics = {
            "loss": float(_reduce(objective, trainer) / world),
            "grad_norm": grad,
            "training_stage": 1.0,
            "loss_control": float(global_stats[0] / global_stats[2].clamp_min(1)),
            "control_accuracy": float(global_stats[1] / global_stats[2].clamp_min(1)),
            "control_update_samples": float(global_stats[2]),
            "optimizer_batch_fill_ratio": float(global_stats[2] / (capacity * world)),
            "optimizer_step_wall_seconds": time.perf_counter() - started,
        }
        for j, name in enumerate(("listen", "motion", "idle")):
            if global_stats[12 + j] > 0:
                metrics[f"control_accuracy_{name}"] = float(
                    global_stats[9 + j] / global_stats[12 + j]
                )
        for j, key in enumerate(("latest_instruction", "instruction_memory")):
            denom = global_stats[5 + 3 * j]
            if denom > 0:
                metrics["loss_" + key] = float(global_stats[3 + 3 * j] / denom)
                metrics[key + "_token_accuracy"] = float(global_stats[4 + 3 * j] / denom)
        _performance_metrics(
            trainer, metrics, started=started, active_windows=float(global_stats[2])
        )
        end = index + 1 == limit
        if end:
            del cache
            _finish(
                trainer,
                complete=limit == total_steps,
                reason="natural_source_end" if limit == total_steps else "optimizer_budget",
            )
        yield (metrics, end)


def _build_replay_unprefetched(trainer, sources):
    model = trainer.accelerator.unwrap_model(trainer.model)
    if any((p.requires_grad for p in model.vlm_model.parameters())) or any(
        (p.requires_grad for p in model.control_head.parameters())
    ):
        raise RuntimeError("Replay requires frozen Qwen and control weights")
    ids = [str(s["source_id"]) for s in sources]
    cache = model.begin_source(ids)
    records = [[] for _ in sources]
    stride = int(model.action_exec_horizon)
    for offset in range(0, max((len(s["steps"]) for s in sources)), stride):
        steps = [s["steps"][offset] if offset < len(s["steps"]) else None for s in sources]
        if any((s is not None and (not s["update_semantic_cache"]) for s in steps)):
            raise RuntimeError("Stage 2 semantic replay lost source-local Qwen cadence")
        packed = trainer._pack_stream_batch(steps)
        with torch.no_grad(), trainer.accelerator.autocast():
            condition = model.encode_stream_input(
                source_ids=ids,
                kv_cache=cache,
                update_semantic_cache=[s is not None for s in steps],
                vlm_hidden_states=None,
                attention_mask=packed["attention_mask"],
                stream_input_ids=packed["stream_input_ids"],
                stream_input_features=packed["stream_input_features"],
                stream_feature_attention_mask=packed["stream_feature_attention_mask"],
            )
        cache = condition.kv_cache
        cache.detach()
        for row, step in enumerate(steps):
            if step is not None:
                mask = condition.attention_mask[row, :-1].bool()
                records[row].append(
                    {
                        "hidden": condition.vlm_hidden_states[row, :-1][mask].detach().cpu(),
                        "memory": condition.memory_token[row].detach().cpu(),
                        "logits": condition.control_logits[row].detach().cpu(),
                    }
                )
    del cache
    entries, groups = ([], [[], [], []])
    for source, semantic in zip(sources, records):
        for step in source["steps"]:
            semantic_index = int(step["semantic_window_index"])
            if not 0 <= semantic_index < len(semantic):
                raise RuntimeError("Action window refers to missing frozen semantic context")
            groups[action_stratum(step)].append(len(entries))
            entries.append((step, semantic[semantic_index]))
    return (entries, groups)


def _build_replay(trainer, sources):
    if not sources:
        return ([], [[], [], []])
    if not bool(getattr(trainer.train_cfg, "stage2_data_prefetch", True)):
        return _build_replay_unprefetched(trainer, sources)
    model = trainer.accelerator.unwrap_model(trainer.model)
    if any((p.requires_grad for p in model.vlm_model.parameters())) or any(
        (p.requires_grad for p in model.control_head.parameters())
    ):
        raise RuntimeError("Replay requires frozen Qwen and control weights")
    ids = [str(s["source_id"]) for s in sources]
    cache = model.begin_source(ids)
    records = [[] for _ in sources]
    stride = int(model.action_exec_horizon)

    def prepare(offset):
        steps = [s["steps"][offset] if offset < len(s["steps"]) else None for s in sources]
        if any((s is not None and (not s["update_semantic_cache"]) for s in steps)):
            raise RuntimeError("Stage 2 lost source-local Qwen cadence")
        packed = pack_frozen_audio(steps)
        if trainer.device.type == "cuda":
            packed = pin_tensors(packed)
        return (steps, packed)

    offsets = range(0, max((len(s["steps"]) for s in sources)), stride)
    with cpu_lookahead(offsets, prepare) as batches:
        for steps, cpu_batch in batches:
            packed = to_device(cpu_batch, trainer.device)
            with torch.no_grad(), trainer.accelerator.autocast():
                condition = model.encode_stream_input(
                    source_ids=ids,
                    kv_cache=cache,
                    update_semantic_cache=[s is not None for s in steps],
                    vlm_hidden_states=None,
                    **packed,
                )
            cache = condition.kv_cache.detach()
            hidden = condition.vlm_hidden_states[:, :-1].detach().cpu()
            mask = condition.attention_mask[:, :-1].detach().cpu().bool()
            memory = condition.memory_token.detach().cpu()
            logits = condition.control_logits.detach().cpu()
            for row, step in enumerate(steps):
                if step is not None:
                    records[row].append(
                        dict(
                            hidden=hidden[row][mask[row]],
                            memory=memory[row].clone(),
                            logits=logits[row].clone(),
                        )
                    )
    del cache
    entries, groups = ([], [[], [], []])
    for source, semantic in zip(sources, records):
        for step in source["steps"]:
            i = int(step["semantic_window_index"])
            if not 0 <= i < len(semantic):
                raise RuntimeError("Action window refers to missing frozen semantic context")
            groups[action_stratum(step)].append(len(entries))
            entries.append((step, semantic[i]))
    return (entries, groups)


def _replay_condition(records, device):
    hidden = torch.nn.utils.rnn.pad_sequence([r["hidden"] for r in records], batch_first=True).to(
        device
    )
    lengths = torch.tensor([len(r["hidden"]) for r in records], device=device)
    mask = (torch.arange(hidden.shape[1], device=device)[None] < lengths[:, None]).long()
    logits = torch.stack([r["logits"] for r in records]).to(device)
    probabilities = logits.float().softmax(-1)
    return {
        "condition_hidden_states": torch.cat(
            (hidden, hidden.new_zeros(len(records), 1, hidden.shape[-1])), 1
        ),
        "condition_attention_mask": torch.cat((mask, mask.new_ones(len(records), 1)), 1),
        "control_logits": logits,
        "control_probabilities": probabilities,
        "control_condition_weights": F.one_hot(logits.argmax(-1), 3).float(),
        "control_entropy": -(probabilities * probabilities.clamp_min(1e-08).log()).sum(-1),
        "memory_token": torch.stack([r["memory"] for r in records]).to(device),
    }


def _iter_action_stage_replacement(trainer, sources, *, budget):
    build_started = time.perf_counter()
    entries, groups = _build_replay(trainer, sources)
    build_seconds = time.perf_counter() - build_started
    cfg, world = (trainer.train_cfg, int(trainer.accelerator.num_processes))
    batch_size = int(cfg.train_batch_size)
    global_windows = _reduce(torch.tensor(len(entries), device=trainer.device), trainer)
    total_steps = max(1, math.ceil(int(global_windows) / (batch_size * world)))
    limit = min(total_steps, budget) if budget is not None else total_steps
    if trainer.accelerator.is_main_process:
        print(
            f"[stage2] source_pool/rank={len(sources)} raw_windows/global={int(global_windows)} action_updates={total_steps} budget={limit} semantic_build={build_seconds:.2f}s",
            flush=True,
        )
    generator = torch.Generator().manual_seed(
        int(trainer.cfg.seed or 42) + trainer.global_step * 1009 + trainer.accelerator.process_index
    )
    from movens_live.models.motion_branch import QwenStreamingKVCache

    for index in range(limit):
        started = time.perf_counter()
        chosen, kinds = sample_replay_indices(
            groups,
            batch_size,
            generator,
            cfg.stage2_motion_fraction,
            cfg.stage2_transition_fraction,
        )
        selected = [entries[i] for i in chosen]
        steps = [dict(step, update_semantic_cache=False) for step, _ in selected]
        ids = [str(s["source_id"]) for s in steps]
        reused = _replay_condition([record for _, record in selected], trainer.device)
        cache = QwenStreamingKVCache.empty(ids)
        trainer.optimizer.zero_grad(set_to_none=True)
        with trainer.accelerator.no_sync(trainer.model):
            with trainer.accelerator.autocast():
                losses, _ = trainer._forward_stream_batch(
                    trainer.model,
                    ids,
                    steps,
                    cache,
                    trainer.flow_random_sampler,
                    reused_condition=reused,
                )
                objective = losses["action_loss"].mean()
                for key, weight in (
                    ("joint_velocity_loss", cfg.joint_velocity_loss_weight),
                    ("joint_acceleration_loss", cfg.joint_acceleration_loss_weight),
                    ("root_continuity_loss", cfg.root_continuity_loss_weight),
                    ("stationary_root_height_loss", cfg.stationary_root_height_loss_weight),
                ):
                    objective = objective + float(weight) * losses[key].mean()
                duration_count = losses["motion_duration_target_mask"].sum()
                global_duration_count = _reduce(duration_count, trainer)
                duration_sum = losses["motion_duration_loss"].sum()
                objective = (
                    objective
                    + cfg.motion_duration_loss_weight
                    * world
                    * duration_sum
                    / global_duration_count.clamp_min(1.0)
                )
            grad = _optimize(trainer, objective)
        row = _reduce(
            torch.stack(
                (
                    objective.detach(),
                    losses["action_loss"].mean().detach(),
                    duration_sum.detach(),
                    duration_count,
                    losses["motion_duration_mae_seconds"].sum().detach(),
                    *[
                        losses["action_loss"][kinds.to(trainer.device).eq(i)].sum().detach()
                        for i in range(3)
                    ],
                    *[
                        torch.tensor(int(kinds.eq(i).sum()), device=trainer.device)
                        for i in range(3)
                    ],
                )
            ),
            trainer,
        )
        metrics = {
            "loss": float(row[0] / world),
            "loss_action": float(row[1] / world),
            "grad_norm": grad,
            "training_stage": 2.0,
            "optimizer_batch_fill_ratio": 1.0,
            "replay_build_seconds": build_seconds if index == 0 else 0.0,
            "optimizer_step_wall_seconds": time.perf_counter() - started,
        }
        for i, name in enumerate(("motion", "transition", "stationary")):
            metrics[f"sample_fraction_{name}"] = float(row[8 + i] / (batch_size * world))
            if row[8 + i] > 0:
                metrics[f"loss_action_{name}"] = float(row[5 + i] / row[8 + i])
        if row[3] > 0:
            metrics["loss_motion_duration"] = float(row[2] / row[3])
            metrics["motion_duration_mae_seconds"] = float(row[4] / row[3])
            metrics["motion_duration_target_samples"] = float(row[3])
        _performance_metrics(
            trainer,
            metrics,
            started=started,
            active_windows=batch_size * world,
            setup_seconds=build_seconds if index == 0 else 0.0,
        )
        end = index + 1 == limit
        trainer.accelerator.unwrap_model(trainer.model)._latest_reusable_condition = None
        trainer._last_forward_condition = None
        if end:
            entries.clear()
            _finish(
                trainer,
                complete=limit == total_steps,
                reason="replay_pool_end" if limit == total_steps else "optimizer_budget",
            )
        yield (metrics, end)


def _iter_action_stage(trainer, sources, *, budget):
    if not single_pass_enabled(trainer.train_cfg):
        yield from _iter_action_stage_replacement(trainer, sources, budget=budget)
        return
    build_started = time.perf_counter()
    entries, groups = _build_replay(trainer, sources)
    cfg, world = (trainer.train_cfg, int(trainer.accelerator.num_processes))
    rank = int(trainer.accelerator.process_index)
    counts = torch.tensor([len(g) for g in groups], device=trainer.device, dtype=torch.long)
    all_counts = [torch.empty_like(counts) for _ in range(world)]
    if world > 1:
        dist.all_gather(all_counts, counts)
    else:
        all_counts[0] = counts
    quotas = allocate_quotas(
        torch.stack(all_counts).cpu(), cfg.stage2_motion_fraction, cfg.stage2_transition_fraction
    )
    pool_index = int(getattr(trainer, "_stage2_completed_groups", 0))
    generator = torch.Generator().manual_seed(
        int(trainer.cfg.seed or 42) + pool_index * 1009 + rank
    )
    order, kinds = unique_replay_order(groups, quotas[rank], generator)
    batch_size = int(cfg.train_batch_size)
    total_steps = math.ceil(int(quotas.sum(1).max()) / batch_size)
    if total_steps <= 0:
        raise RuntimeError("Empty global stage-2 source pool")
    limit = min(total_steps, budget) if budget is not None else total_steps
    build_seconds = time.perf_counter() - build_started
    if trainer.accelerator.is_main_process:
        print(
            f"[stage2 single-pass] pool={pool_index} unique/global={quotas.sum(0).tolist()} available/global={torch.stack(all_counts).sum(0).tolist()} updates={total_steps} budget={limit} semantic_build={build_seconds:.2f}s",
            flush=True,
        )
    prefetch = bool(getattr(cfg, "stage2_data_prefetch", True))

    def prepare(index):
        chosen = order[index * batch_size : (index + 1) * batch_size]
        steps = [dict(entries[i][0], update_semantic_cache=False) for i in chosen]
        if not steps:
            return (steps, None, None)
        records = [entries[i][1] for i in chosen]
        if not prefetch:
            return (steps, records, None)
        packed = trainer._pack_stream_batch(steps, device=torch.device("cpu"))
        reused = _replay_condition(records, torch.device("cpu"))
        if trainer.device.type == "cuda":
            packed, reused = (pin_tensors(packed), pin_tensors(reused))
        return (steps, reused, packed)

    from movens_live.models.motion_branch import QwenStreamingKVCache

    model = trainer.accelerator.unwrap_model(trainer.model)
    with cpu_lookahead(range(limit), prepare, enabled=prefetch) as batches:
        iterator = iter(batches)
        for index in range(limit):
            started = time.perf_counter()
            steps, reused, packed = next(iterator)
            n = len(steps)
            batch_kinds = kinds[index * batch_size : (index + 1) * batch_size].to(trainer.device)
            random_batch = stage2_flow_batch(
                trainer.flow_random_sampler,
                batch_size=batch_size,
                active_rows=n,
                action_shape=(trainer.ac_chunk, trainer.ac_dim),
                device=trainer.device,
            )
            trainer.optimizer.zero_grad(set_to_none=True)
            with trainer.accelerator.no_sync(trainer.model):
                if n:
                    if prefetch:
                        reused, packed = (
                            to_device(reused, trainer.device),
                            to_device(packed, trainer.device),
                        )
                    else:
                        reused = _replay_condition(reused, trainer.device)
                    ids = [str(s["source_id"]) for s in steps]
                    with trainer.accelerator.autocast():
                        losses, _ = trainer._forward_stream_batch(
                            trainer.model,
                            ids,
                            steps,
                            QwenStreamingKVCache.empty(ids),
                            trainer.flow_random_sampler,
                            reused_condition=reused,
                            packed_batch=packed,
                            random_batch=random_batch,
                        )
                        action_sum = losses["action_loss"].sum()
                        objective = action_sum / batch_size
                        for key, weight in (
                            ("joint_velocity_loss", cfg.joint_velocity_loss_weight),
                            ("joint_acceleration_loss", cfg.joint_acceleration_loss_weight),
                            ("root_continuity_loss", cfg.root_continuity_loss_weight),
                            ("stationary_root_height_loss", cfg.stationary_root_height_loss_weight),
                        ):
                            objective = objective + float(weight) * losses[key].sum() / batch_size
                        duration_count = losses["motion_duration_target_mask"].sum()
                        duration_sum = losses["motion_duration_loss"].sum()
                        duration_mae = losses["motion_duration_mae_seconds"].sum()
                        sums = [losses["action_loss"][batch_kinds.eq(k)].sum() for k in range(3)]
                else:
                    objective = sum(
                        (p.reshape(-1)[0] * 0.0 for p in model.parameters() if p.requires_grad)
                    )
                    action_sum = duration_count = duration_sum = duration_mae = objective * 0.0
                    sums = [objective * 0.0] * 3
                global_duration_count = _reduce(duration_count, trainer)
                objective = (
                    objective
                    + cfg.motion_duration_loss_weight
                    * world
                    * duration_sum
                    / global_duration_count.clamp_min(1.0)
                )
                grad = _optimize(trainer, objective)
            row = _reduce(
                torch.stack(
                    (
                        objective.detach(),
                        action_sum.detach(),
                        duration_sum.detach(),
                        duration_count.detach(),
                        duration_mae.detach(),
                        *[x.detach() for x in sums],
                        *[
                            torch.tensor(int(batch_kinds.eq(k).sum()), device=trainer.device)
                            for k in range(3)
                        ],
                    )
                ),
                trainer,
            )
            active = float(row[8:11].sum())
            metrics = dict(
                loss=float(row[0] / world),
                loss_action=float(row[1] / max(active, 1.0)),
                grad_norm=grad,
                training_stage=2.0,
                optimizer_batch_fill_ratio=active / (batch_size * world),
                replay_build_seconds=build_seconds if index == 0 else 0.0,
                optimizer_step_wall_seconds=time.perf_counter() - started,
            )
            for k, name in enumerate(("motion", "transition", "stationary")):
                metrics[f"sample_fraction_{name}"] = float(row[8 + k] / max(active, 1.0))
                if row[8 + k] > 0:
                    metrics[f"loss_action_{name}"] = float(row[5 + k] / row[8 + k])
            if row[3] > 0:
                metrics.update(
                    loss_motion_duration=float(row[2] / row[3]),
                    motion_duration_mae_seconds=float(row[4] / row[3]),
                    motion_duration_target_samples=float(row[3]),
                )
            _performance_metrics(
                trainer,
                metrics,
                started=started,
                active_windows=active,
                setup_seconds=build_seconds if index == 0 else 0.0,
            )
            end = index + 1 == limit
            model._latest_reusable_condition = None
            trainer._last_forward_condition = None
            if end:
                complete = limit == total_steps
                if complete:
                    trainer._stage2_completed_groups = pool_index + 1
                _finish(
                    trainer,
                    complete=complete,
                    reason="single_pass_pool_end" if complete else "optimizer_budget",
                )
            yield (metrics, end)


def iter_staged_steps(trainer, batch, *, global_step_start, local_step, max_optimizer_events=None):
    if max_optimizer_events is not None and max_optimizer_events <= 0:
        return
    if (
        trainer.train_cfg.data_parallel != "ddp"
        or trainer.train_cfg.gradient_accumulation_steps != 1
    ):
        raise ValueError("Staged training currently requires DDP and gradient_accumulation_steps=1")
    sources = list(batch["sources"])
    if (
        not sources
        or len(sources) < trainer._source_batch_size()
        or (trainer.train_cfg.stage == 2 and len(sources) != trainer._source_batch_size())
    ):
        raise ValueError("Staged training requires a full configured source pool")
    if single_pass_enabled(trainer.train_cfg):
        sources = [s for s in sources if not s.get("_stage2_padding", False)]
    trainer._at_source_group_boundary = False
    trainer._last_source_group_complete = False
    trainer._last_cache_state = "live_staged_source"
    trainer.global_step, trainer.local_step = (int(global_step_start), int(local_step))
    iterator = _iter_control_stage if trainer.train_cfg.stage == 1 else _iter_action_stage
    try:
        for emitted, (metrics, end) in enumerate(
            iterator(trainer, sources, budget=max_optimizer_events)
        ):
            trainer.global_step = int(global_step_start) + emitted
            yield (True, metrics, end)
    finally:
        trainer.accelerator.unwrap_model(trainer.model)._latest_reusable_condition = None
        trainer._last_forward_condition = None
