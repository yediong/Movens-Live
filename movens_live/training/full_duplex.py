from __future__ import annotations
import json
import math
import multiprocessing
import os
import time
import collections
import itertools
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
from movens_live.models.motion_branch import MotionBranch, QwenStreamingKVCache, SemanticKVCache
from movens_live.data.qwen_streaming_audio import (
    INSTRUCTION_RECENCY_AUX_QUERIES,
    INSTRUCTION_RECENCY_SLOT_IDS,
)
from movens_live.data.full_duplex_timing import ACTION_CHUNK_FRAMES, ACTION_EXEC_FRAMES, MOTION_FPS
from movens_live.data.full_duplex_audio_command_dataset import (
    IDLE_TOKEN_ID,
    LISTEN_TOKEN_ID,
    MOTION_TOKEN_ID,
)
from movens_live.training.distributed_flow_sampling import (
    DelaySamplingConfig,
    DistributedFlowRandomSampler,
)
from movens_live.training.flow_matching import FlowMatchingTrainer
from movens_live.data.speech_visual_qa_dataset import bind_speech_batch, modality_batches
from movens_live.models.movens import speech_auxiliary_losses
from movens_live.training.trainer import worker_init_fn
from movens_live.utils import initialize_overwatch

overwatch = initialize_overwatch(__name__)
_MOVENS_COMPACT_WANDB_METRICS = frozenset(
    {
        "train/loss",
        "train/loss_action",
        "train/speech_reply_loss",
        "train/speech_qa_loss",
        "train/speech_qa_token_accuracy",
        "train/speech_qa_target_tokens",
        "eval/speech_reply_loss",
        "eval/speech_reply_balanced_accuracy",
        "eval/speech_qa_loss",
        "eval/speech_qa_token_accuracy",
        "eval/speech_qa_target_tokens",
        "eval/speech_closed_loop_joint_rmse_rad",
        "eval/speech_closed_loop_root_xy_rmse_m",
        "eval/speech_closed_loop_root_z_rmse_m",
        "eval/speech_closed_loop_root_rotation_deg",
        "eval/speech_closed_loop_joint_velocity_error_rad_s",
        "eval/speech_closed_loop_joint_acceleration_error_rad_s2",
        "train/loss_action_idle",
        "train/loss_action_listen",
        "train/loss_action_motion",
        "train/loss_action_turn_taking",
        "train/loss_action_interruption",
        "train/loss_action_emergency_stop",
        "train/loss_action_safe_hold",
        "train/loss_action_backchannel",
        "train/loss_action_hesitation",
        "train/loss_action_pause",
        "train/loss_source_group",
        "train/loss_control",
        "train/loss_stop_enter",
        "train/loss_stop_stay",
        "train/loss_stop_release",
        "train/loss_motion_duration",
        "train/motion_duration_mae_seconds",
        "train/motion_duration_target_samples",
        "train/loss_latest_instruction",
        "train/latest_instruction_token_accuracy",
        "train/latest_instruction_target_samples",
        "train/loss_instruction_memory",
        "train/instruction_memory_token_accuracy",
        "train/instruction_memory_target_samples",
        "train/loss_smooth_weighted",
        "train/loss_stationary_root_height",
        "train/control_accuracy",
        "train/control_accuracy_listen",
        "train/control_accuracy_motion",
        "train/control_accuracy_idle",
        "train/loss_control_turn_taking",
        "train/loss_control_interruption",
        "train/loss_control_emergency_stop",
        "train/loss_control_safe_hold",
        "train/loss_control_backchannel",
        "train/loss_control_hesitation",
        "train/loss_control_pause",
        "train/control_accuracy_turn_taking",
        "train/control_accuracy_interruption",
        "train/control_accuracy_emergency_stop",
        "train/control_accuracy_safe_hold",
        "train/control_accuracy_backchannel",
        "train/control_accuracy_hesitation",
        "train/control_accuracy_pause",
        "train/epoch",
        "train/lr_act",
        "train/lr_control",
        "train/grad_norm_act",
        "train/max_gpu_memory_gb",
        "train/gpu_memory_allocated_gib",
        "train/gpu_memory_reserved_gib",
        "train/qwen_cache_tokens",
        "train/qwen_cache_valid_tokens",
        "train/qwen_cache_garbage_ratio",
        "train/qwen_cache_compactions",
        "train/optimizer_batch_fill_ratio",
        "speed/data_wait_seconds",
        "speed/source_step_seconds",
        "speed/active_windows_per_second",
        "speed/checkpoint_wall_seconds",
        "speed/quality_gpu_pause_seconds",
        "eval/loss",
        "eval/loss_action",
        "eval/loss_action_idle",
        "eval/loss_action_listen",
        "eval/loss_action_motion",
        "eval/loss_action_turn_taking",
        "eval/loss_action_interruption",
        "eval/loss_action_emergency_stop",
        "eval/loss_action_safe_hold",
        "eval/loss_action_backchannel",
        "eval/loss_action_hesitation",
        "eval/loss_action_pause",
        "eval/loss_control",
        "eval/cpu_prefetch_sources_ready",
        "eval/cpu_prefetch_bytes_ready",
        "eval/cpu_prefetch_complete",
        "eval/wall_seconds",
        "eval/data_wait_seconds",
        "eval/model_wall_seconds",
        "eval/sources_per_second",
        "eval/loss_stop_enter",
        "eval/loss_stop_stay",
        "eval/loss_stop_release",
        "eval/loss_motion_duration",
        "eval/motion_duration_mae_seconds",
        "eval/motion_duration_target_samples",
        "eval/loss_latest_instruction",
        "eval/latest_instruction_token_accuracy",
        "eval/latest_instruction_target_samples",
        "eval/loss_instruction_memory",
        "eval/instruction_memory_token_accuracy",
        "eval/instruction_memory_target_samples",
        "eval/loss_smooth_weighted",
        "eval/loss_stationary_root_height",
        "eval/control_accuracy",
        "eval/loss_control_turn_taking",
        "eval/loss_control_interruption",
        "eval/loss_control_emergency_stop",
        "eval/loss_control_safe_hold",
        "eval/loss_control_backchannel",
        "eval/loss_control_hesitation",
        "eval/loss_control_pause",
        "eval/control_accuracy_turn_taking",
        "eval/control_accuracy_interruption",
        "eval/control_accuracy_emergency_stop",
        "eval/control_accuracy_safe_hold",
        "eval/control_accuracy_backchannel",
        "eval/control_accuracy_hesitation",
        "eval/control_accuracy_pause",
        "eval/stop_idle_latency_seconds",
        "eval/stop_idle_persistence_seconds",
        "eval/stop_false_motion_reactivation_rate",
        "eval/interruption_listen_latency_seconds",
        "eval/interruption_direct_transition_rate",
        "eval/backchannel_motion_preservation_rate",
        "eval/backchannel_false_interruption_rate",
        "eval/pause_premature_motion_rate",
        "eval/pause_motion_timing_mae_seconds",
        "eval/hesitation_premature_motion_rate",
        "eval/hesitation_final_over_provisional_accuracy",
    }
)


def _local_validation_batch_budget(global_batch_budget: int, world_size: int) -> int:
    budget = int(global_batch_budget)
    if budget < 0:
        return -1
    if budget == 0:
        return 0
    return int(math.ceil(budget / float(max(int(world_size), 1))))


def _control_no_motion_loss(control_logits: torch.Tensor) -> torch.Tensor:
    if control_logits.ndim != 2 or control_logits.shape[-1] != 3:
        raise ValueError(
            f"Serial-control logits must have shape [batch, 3], got {tuple(control_logits.shape)}"
        )
    logits = control_logits.float()
    return torch.logsumexp(logits, dim=-1) - torch.logsumexp(
        logits[:, [LISTEN_TOKEN_ID, IDLE_TOKEN_ID]], dim=-1
    )


def _stop_control_supervision_weights(
    source: dict[str, Any], semantic_steps: list[dict[str, Any]]
) -> tuple[list[float], list[float], int]:
    enter = [0.0] * len(semantic_steps)
    stay = [0.0] * len(semantic_steps)
    if str(source.get("interaction_mode", "")) != "emergency-stop":
        return (enter, stay, 0)
    if not semantic_steps:
        raise ValueError("Emergency-stop source has no semantic steps")
    frames = [int(step["semantic_frame_id"]) for step in semantic_steps]
    labels = [int(step["control_label"]) for step in semantic_steps]
    if any((right <= left for (left, right) in zip(frames, frames[1:]))):
        raise ValueError("Semantic frame IDs must be strictly increasing")
    events = tuple(source.get("control_command_events", ()))
    if not events:
        raise ValueError(
            f"Emergency-stop source has no control-command event metadata: source={source.get('source_id', '<unknown>')}"
        )
    occupied_entries: set[int] = set()
    for event in events:
        response_frame = int(event["speech_start_frame"]) + int(event["reaction_frames"])
        idle_start = next(
            (
                index
                for (index, (frame, label)) in enumerate(zip(frames, labels))
                if frame >= response_frame and label == IDLE_TOKEN_ID
            ),
            len(semantic_steps),
        )
        if idle_start >= len(semantic_steps):
            raise ValueError(
                f"Emergency-stop source has no GT idle response after its command: source={source.get('source_id', '<unknown>')}"
            )
        if idle_start in occupied_entries:
            raise ValueError(
                f"Two Stop events map to the same idle decision: source={source.get('source_id', '<unknown>')} semantic_index={idle_start}"
            )
        occupied_entries.add(idle_start)
        idle_end = idle_start
        while idle_end < len(labels) and labels[idle_end] == IDLE_TOKEN_ID:
            idle_end += 1
        idle_count = idle_end - idle_start
        if idle_count <= 0:
            raise AssertionError("Stop idle segment is unexpectedly empty")
        enter[idle_start] += 1.0
        per_step = 1.0 / float(idle_count)
        for index in range(idle_start, idle_end):
            stay[index] += per_step
    return (enter, stay, len(events))


def _stop_control_release_weights(
    source: dict[str, Any], semantic_steps: list[dict[str, Any]]
) -> tuple[list[float], int]:
    release = [0.0] * len(semantic_steps)
    if str(source.get("interaction_mode", "")) != "emergency-stop":
        return (release, 0)
    if not semantic_steps:
        raise ValueError("Emergency-stop source has no semantic steps")
    frames = [int(step["semantic_frame_id"]) for step in semantic_steps]
    labels = [int(step["control_label"]) for step in semantic_steps]
    if any((right <= left for (left, right) in zip(frames, frames[1:]))):
        raise ValueError("Semantic frame IDs must be strictly increasing")
    events = tuple(source.get("control_command_events", ()))
    if not events:
        raise ValueError(
            f"Emergency-stop source has no control-command event metadata: source={source.get('source_id', '<unknown>')}"
        )
    occupied_releases: set[int] = set()
    for event in events:
        response_frame = int(event["speech_start_frame"]) + int(event["reaction_frames"])
        idle_start = next(
            (
                index
                for (index, (frame, label)) in enumerate(zip(frames, labels))
                if frame >= response_frame and label == IDLE_TOKEN_ID
            ),
            len(semantic_steps),
        )
        if idle_start >= len(semantic_steps):
            raise ValueError(
                f"Emergency-stop source has no GT idle response after its command: source={source.get('source_id', '<unknown>')}"
            )
        release_index = idle_start
        while release_index < len(labels) and labels[release_index] == IDLE_TOKEN_ID:
            release_index += 1
        if release_index >= len(labels):
            continue
        if release_index in occupied_releases:
            raise ValueError(
                f"Two Stop events map to the same release decision: source={source.get('source_id', '<unknown>')} semantic_index={release_index}"
            )
        occupied_releases.add(release_index)
        release[release_index] = 1.0
    return (release, len(occupied_releases))


def _control_event_eval_sums(
    source: dict[str, Any],
    semantic_steps: list[dict[str, Any]],
    predicted_control_ids: list[int] | torch.Tensor,
    *,
    motion_fps: int = MOTION_FPS,
    action_exec_horizon: int = ACTION_EXEC_FRAMES,
) -> dict[str, float]:
    if isinstance(predicted_control_ids, torch.Tensor):
        predictions = [
            int(value) for value in predicted_control_ids.detach().cpu().reshape(-1).tolist()
        ]
    else:
        predictions = [int(value) for value in predicted_control_ids]
    if len(semantic_steps) != len(predictions):
        raise ValueError(
            f"Control-event evaluation needs one prediction per semantic step: steps={len(semantic_steps)} predictions={len(predictions)}"
        )
    if int(motion_fps) <= 0 or int(action_exec_horizon) <= 0:
        raise ValueError("Control-event timing constants must be positive")
    result = {
        "stop_idle_latency_seconds_sum": 0.0,
        "stop_idle_latency_count": 0.0,
        "stop_idle_persistence_seconds_sum": 0.0,
        "stop_idle_persistence_count": 0.0,
        "stop_false_motion_reactivation_sum": 0.0,
        "stop_false_motion_reactivation_count": 0.0,
        "interruption_listen_latency_seconds_sum": 0.0,
        "interruption_listen_latency_count": 0.0,
        "interruption_direct_transition_sum": 0.0,
        "interruption_direct_transition_count": 0.0,
        "backchannel_motion_decision_sum": 0.0,
        "backchannel_motion_decision_count": 0.0,
        "backchannel_false_interruption_sum": 0.0,
        "backchannel_false_interruption_count": 0.0,
        "pause_premature_motion_sum": 0.0,
        "pause_premature_motion_count": 0.0,
        "pause_motion_timing_error_seconds_sum": 0.0,
        "pause_motion_timing_error_count": 0.0,
        "hesitation_premature_motion_sum": 0.0,
        "hesitation_premature_motion_count": 0.0,
        "hesitation_final_over_provisional_sum": 0.0,
        "hesitation_final_over_provisional_count": 0.0,
    }
    if not semantic_steps:
        return result
    frames = [int(step["semantic_frame_id"]) for step in semantic_steps]
    labels = [int(step["control_label"]) for step in semantic_steps]
    if any((right <= left for (left, right) in zip(frames, frames[1:]))):
        raise ValueError("Semantic frame IDs must be strictly increasing")
    terminal_frame = frames[-1] + int(action_exec_horizon)

    def first_index_at_or_after(frame: int, *, start: int = 0) -> int:
        for index in range(max(int(start), 0), len(frames)):
            if frames[index] >= int(frame):
                return index
        return len(frames)

    def first_label_at_or_after(frame: int, label: int, *, start: int = 0) -> int:
        for index in range(first_index_at_or_after(frame, start=start), len(frames)):
            if labels[index] == int(label):
                return index
        return len(frames)

    def segment_end(start: int, label: int) -> int:
        end = int(start)
        while end < len(labels) and labels[end] == int(label):
            end += 1
        return end

    if str(source.get("interaction_mode", "")) == "emergency-stop":
        for event in source.get("control_command_events", ()):
            response_frame = int(event["speech_start_frame"]) + int(event["reaction_frames"])
            search_start = first_index_at_or_after(response_frame)
            gt_idle_start = first_label_at_or_after(
                response_frame, IDLE_TOKEN_ID, start=search_start
            )
            if gt_idle_start >= len(frames):
                raise ValueError(
                    f"Emergency-stop source has no GT idle response after its command: source={source.get('source_id', '<unknown>')}"
                )
            gt_idle_end = segment_end(gt_idle_start, IDLE_TOKEN_ID)
            deadline_frame = frames[gt_idle_end] if gt_idle_end < len(frames) else terminal_frame
            predicted_idle = next(
                (
                    index
                    for index in range(search_start, gt_idle_end)
                    if predictions[index] == IDLE_TOKEN_ID
                ),
                gt_idle_end,
            )
            if predicted_idle < gt_idle_end:
                predicted_frame = frames[predicted_idle]
                predicted_idle_end = predicted_idle
                while (
                    predicted_idle_end < gt_idle_end
                    and predictions[predicted_idle_end] == IDLE_TOKEN_ID
                ):
                    predicted_idle_end += 1
                persistence_end_frame = (
                    frames[predicted_idle_end]
                    if predicted_idle_end < len(frames)
                    else terminal_frame
                )
                persistence_seconds = max(persistence_end_frame - predicted_frame, 0) / float(
                    motion_fps
                )
                latency_seconds = max(predicted_frame - response_frame, 0) / float(motion_fps)
            else:
                latency_seconds = max(deadline_frame - response_frame, 0) / float(motion_fps)
                persistence_seconds = 0.0
            result["stop_idle_latency_seconds_sum"] += latency_seconds
            result["stop_idle_latency_count"] += 1.0
            result["stop_idle_persistence_seconds_sum"] += persistence_seconds
            result["stop_idle_persistence_count"] += 1.0
            seen_idle = False
            false_reactivation = False
            for prediction in predictions[search_start:gt_idle_end]:
                if prediction == IDLE_TOKEN_ID:
                    seen_idle = True
                elif seen_idle and prediction == MOTION_TOKEN_ID:
                    false_reactivation = True
                    break
            result["stop_false_motion_reactivation_sum"] += float(false_reactivation)
            result["stop_false_motion_reactivation_count"] += 1.0
    if str(source.get("interaction_mode", "")) == "interruption":
        speech_starts = [int(frame) for frame in source.get("interruption_start_frames", ())]
        listen_starts = [int(frame) for frame in source.get("turn_listen_start_frames", ())[1:]]
        if len(speech_starts) != len(listen_starts):
            raise ValueError(
                f"Interruption event metadata is inconsistent: speech={len(speech_starts)} listen={len(listen_starts)}"
            )
        for speech_frame, listen_frame in zip(speech_starts, listen_starts):
            search_start = first_index_at_or_after(speech_frame)
            gt_listen_start = first_label_at_or_after(
                listen_frame, LISTEN_TOKEN_ID, start=search_start
            )
            if gt_listen_start >= len(frames):
                raise ValueError(
                    f"Interruption source has no GT listen response after its new speech: source={source.get('source_id', '<unknown>')}"
                )
            gt_listen_end = segment_end(gt_listen_start, LISTEN_TOKEN_ID)
            deadline_frame = (
                frames[gt_listen_end] if gt_listen_end < len(frames) else terminal_frame
            )
            predicted_listen = next(
                (
                    index
                    for index in range(search_start, gt_listen_end)
                    if predictions[index] == LISTEN_TOKEN_ID
                ),
                gt_listen_end,
            )
            if predicted_listen < gt_listen_end:
                predicted_frame = frames[predicted_listen]
                direct_transition = float(
                    predicted_listen > 0
                    and predictions[predicted_listen - 1] == MOTION_TOKEN_ID
                    and all(
                        (
                            prediction == MOTION_TOKEN_ID
                            for prediction in predictions[search_start:predicted_listen]
                        )
                    )
                )
                latency_seconds = max(predicted_frame - speech_frame, 0) / float(motion_fps)
            else:
                latency_seconds = max(deadline_frame - speech_frame, 0) / float(motion_fps)
                direct_transition = 0.0
            result["interruption_listen_latency_seconds_sum"] += latency_seconds
            result["interruption_listen_latency_count"] += 1.0
            result["interruption_direct_transition_sum"] += direct_transition
            result["interruption_direct_transition_count"] += 1.0
    if str(source.get("interaction_mode", "")) == "backchannel":
        events = tuple(source.get("backchannel_events", ()))
        if not events:
            raise ValueError(
                f"Backchannel source has no event metadata: source={source.get('source_id', '<unknown>')}"
            )
        for event in events:
            start_frame = int(event["speech_start_frame"])
            end_frame = start_frame + int(event["reaction_frames"])
            event_indices = [
                index for (index, frame) in enumerate(frames) if start_frame <= frame < end_frame
            ]
            if not event_indices:
                raise ValueError(
                    f"Backchannel event contains no semantic decision: source={source.get('source_id', '<unknown>')} frames={start_frame}:{end_frame}"
                )
            if any((labels[index] != MOTION_TOKEN_ID for index in event_indices)):
                raise ValueError(
                    f"Backchannel GT changed control state inside the utterance: source={source.get('source_id', '<unknown>')}"
                )
            motion_count = sum((predictions[index] == MOTION_TOKEN_ID for index in event_indices))
            result["backchannel_motion_decision_sum"] += float(motion_count)
            result["backchannel_motion_decision_count"] += float(len(event_indices))
            result["backchannel_false_interruption_sum"] += float(
                motion_count != len(event_indices)
            )
            result["backchannel_false_interruption_count"] += 1.0
    interaction_mode = str(source.get("interaction_mode", ""))
    if interaction_mode in {"hesitation", "pause"}:
        events = tuple(source.get("disfluency_events", ()))
        if len(events) != 1:
            raise ValueError(
                f"{interaction_mode} source requires exactly one event, got {len(events)}: source={source.get('source_id', '<unknown>')}"
            )
        event = events[0]
        uncertainty_start = int(event["uncertainty_start_frame"])
        final_complete = int(event["final_intent_complete_frame"])
        listen_start = int(event["listen_start_frame"])
        motion_start = int(event["motion_start_frame"])
        if not uncertainty_start < final_complete <= motion_start or listen_start > motion_start:
            raise ValueError(
                f"Invalid disfluency event timeline: uncertainty={uncertainty_start} final={final_complete} listen={listen_start} motion={motion_start}"
            )
        protected_indices = [
            index
            for (index, frame) in enumerate(frames)
            if uncertainty_start <= frame < motion_start
        ]
        if not protected_indices:
            raise ValueError(
                f"Disfluency event has no semantic decision before GT motion: source={source.get('source_id', '<unknown>')}"
            )
        required_listen_indices = [
            index for index in protected_indices if frames[index] >= listen_start
        ]
        if not required_listen_indices or any(
            (labels[index] != LISTEN_TOKEN_ID for index in required_listen_indices)
        ):
            raise ValueError(
                f"Disfluency GT left listen before final intent completed after its causal listen boundary: source={source.get('source_id', '<unknown>')}"
            )
        premature = any((predictions[index] == MOTION_TOKEN_ID for index in protected_indices))
        if interaction_mode == "pause":
            predicted_motion_index = next(
                (
                    index
                    for index in range(first_index_at_or_after(uncertainty_start), len(frames))
                    if predictions[index] == MOTION_TOKEN_ID
                ),
                len(frames),
            )
            predicted_motion_frame = (
                frames[predicted_motion_index]
                if predicted_motion_index < len(frames)
                else terminal_frame
            )
            result["pause_premature_motion_sum"] += float(premature)
            result["pause_premature_motion_count"] += 1.0
            result["pause_motion_timing_error_seconds_sum"] += abs(
                predicted_motion_frame - motion_start
            ) / float(motion_fps)
            result["pause_motion_timing_error_count"] += 1.0
        else:
            first_final_decision = first_index_at_or_after(motion_start)
            final_selected = (
                first_final_decision < len(predictions)
                and predictions[first_final_decision] == MOTION_TOKEN_ID
            )
            result["hesitation_premature_motion_sum"] += float(premature)
            result["hesitation_premature_motion_count"] += 1.0
            result["hesitation_final_over_provisional_sum"] += float(
                not premature and final_selected
            )
            result["hesitation_final_over_provisional_count"] += 1.0
    return result


def _active_continuous_data_contract_identity():
    return {"format": "movens_prepared_sessions_v1"}


def _source_collator(instances: list[dict[str, Any]]) -> dict[str, Any]:
    return {"sources": instances}


def _source_prefetch_factor(
    *, workers: int, local_source_batch: int, queued_batches: int = 2
) -> int:
    workers = max(int(workers), 1)
    local_source_batch = max(int(local_source_batch), 1)
    queued_batches = max(int(queued_batches), 1)
    configured = os.environ.get("MOVENS_DATALOADER_PREFETCH_FACTOR", "").strip()
    if configured:
        return max(int(configured), 1)
    return max(math.ceil(queued_batches * local_source_batch / workers), 1)


class SourceLengthGroupedSampler(Sampler[int]):
    def __init__(
        self,
        dataset,
        *,
        world_size: int,
        batch_size: int,
        optimizer_accumulation_groups: int = 1,
        seed: int,
        single_pass: bool = False,
    ) -> None:
        self.dataset = dataset
        self.world_size = max(int(world_size), 1)
        self.batch_size = max(int(batch_size), 1)
        self.optimizer_accumulation_groups = max(int(optimizer_accumulation_groups), 1)
        self.micro_group_size = self.world_size * self.batch_size
        self.group_size = self.micro_group_size * self.optimizer_accumulation_groups
        self.seed = int(seed)
        self.epoch = 0
        self.single_pass = bool(single_pass)
        self.completed_groups = 0
        estimate = getattr(dataset, "estimated_stream_steps", None)
        if not callable(estimate):
            raise TypeError(
                "Full-duplex length grouping requires dataset.estimated_stream_steps(index)"
            )
        self.lengths = [int(estimate(index)) for index in range(len(dataset))]
        modality = getattr(dataset, "source_modality", None)
        self.modalities = (
            [str(modality(index)) for index in range(len(dataset))] if callable(modality) else None
        )
        if self.modalities is None:
            self.usable_size = len(dataset) - len(dataset) % self.group_size
        else:
            self.usable_size = sum(
                (
                    count - count % self.group_size
                    for count in collections.Counter(self.modalities).values()
                )
            )
        if self.single_pass:
            self.usable_size = math.ceil(len(dataset) / self.group_size) * self.group_size
        if self.usable_size <= 0:
            raise ValueError(
                f"Dataset size {len(dataset)} is smaller than one global group of {self.group_size} sources"
            )
        self.base_usable_size = self.usable_size
        self.defer_max_steps = round(
            float(os.environ.get("MOVENS_DEFER_SOURCE_ABOVE_SECONDS", "0")) * 50
        )
        self.resume_prefix_epoch = int(os.environ.get("MOVENS_RESUME_PREFIX_EPOCH", "0"))
        self.resume_prefix_sources = int(os.environ.get("MOVENS_RESUME_PREFIX_SOURCES", "0"))
        self._deferred_orders = {}
        if self.defer_max_steps and (not self.single_pass):
            self._ordered_indices(0)

    def set_epoch(self, epoch: int) -> None:
        if self.single_pass and int(epoch) != 0:
            raise ValueError("Stage 2 single-pass sampling cannot replay another epoch")
        self.epoch = int(epoch)
        if self.defer_max_steps and (not self.single_pass):
            self._ordered_indices(self.epoch)

    def __len__(self) -> int:
        remaining = self.usable_size - self.completed_groups * self.group_size
        execution_batch = int(getattr(self, "execution_batch_size", self.batch_size))
        multiple = execution_batch * self.world_size * self.optimizer_accumulation_groups
        return remaining - remaining % multiple

    def _ordered_indices(self, epoch: int) -> list[int]:
        if getattr(self, "defer_max_steps", 0) and epoch in self._deferred_orders:
            order = self._deferred_orders[epoch]
            self.usable_size = len(order)
            return list(order)
        if self.single_pass:
            if int(epoch) != 0:
                raise ValueError("Single-pass source order has only epoch 0")
            if hasattr(self, "_single_pass_order"):
                return list(self._single_pass_order)
            generator = torch.Generator().manual_seed(self.seed)
            selected = torch.randperm(len(self.dataset), generator=generator).tolist()
            selected.sort(key=lambda i: self.lengths[i])
            groups = [
                selected[i : i + self.group_size] for i in range(0, len(selected), self.group_size)
            ]
            full = len(selected) // self.group_size
            order = torch.randperm(full, generator=generator).tolist()
            if len(groups) > full:
                order.append(full)
            output = []
            for g in order:
                group_output = []
                group = groups[g]
                for start in range(0, len(group), self.world_size):
                    stratum = group[start : start + self.world_size]
                    stratum += [-1] * (self.world_size - len(stratum))
                    permutation = torch.randperm(self.world_size, generator=generator).tolist()
                    group_output.extend((stratum[i] for i in permutation))
                group_output.extend([-1] * (self.group_size - len(group_output)))
                output.extend(group_output)
            if len(output) != self.usable_size:
                raise RuntimeError("Invalid padded single-pass source order")
            self._single_pass_order = tuple(output)
            return output
        generator = torch.Generator()
        generator.manual_seed(self.seed + int(epoch))
        if self.modalities is None:
            selected_pools = [
                torch.randperm(len(self.dataset), generator=generator).tolist()[
                    : getattr(self, "base_usable_size", self.usable_size)
                ]
            ]
        else:
            selected_pools = []
            for name in sorted(set(self.modalities)):
                pool = [i for (i, value) in enumerate(self.modalities) if value == name]
                order = torch.randperm(len(pool), generator=generator).tolist()
                usable = len(pool) - len(pool) % self.group_size
                selected_pools.append([pool[i] for i in order[:usable]])
        groups = []
        for selected in selected_pools:
            selected.sort(key=lambda index: self.lengths[index])
            groups.extend(
                (
                    selected[offset : offset + self.group_size]
                    for offset in range(0, len(selected), self.group_size)
                )
            )
        group_order = torch.randperm(len(groups), generator=generator).tolist()
        output: list[int] = []
        for group_index in group_order:
            group = sorted(groups[group_index], key=lambda index: (self.lengths[index], index))
            strata = [
                group[offset : offset + self.world_size]
                for offset in range(0, len(group), self.world_size)
            ]
            expected_strata = self.batch_size * self.optimizer_accumulation_groups
            if len(strata) != expected_strata or any(
                (len(stratum) != self.world_size for stratum in strata)
            ):
                raise RuntimeError(
                    f"Failed to form length-aligned Movens-Live strata: strata={len(strata)} expected={expected_strata}"
                )
            microgroup_order = torch.randperm(
                self.optimizer_accumulation_groups, generator=generator
            ).tolist()
            for micro_group in microgroup_order:
                for local_row in range(self.batch_size):
                    stratum = strata[micro_group * self.batch_size + local_row]
                    rank_permutation = torch.randperm(self.world_size, generator=generator).tolist()
                    output.extend(
                        (stratum[rank_permutation[rank]] for rank in range(self.world_size))
                    )
        if self.defer_max_steps:
            prefix = self.resume_prefix_sources if epoch == self.resume_prefix_epoch else 0
            kept = output[:prefix] + [
                i for i in output[prefix:] if self.lengths[i] <= self.defer_max_steps
            ]
            kept = kept[: len(kept) - len(kept) % self.group_size]
            self.usable_size = len(kept)
            self._deferred_orders[epoch] = tuple(kept)
            return kept
        return output

    def __iter__(self):
        epoch = int(self.epoch)
        start = self.completed_groups * self.group_size
        indices = self._ordered_indices(epoch)[start : start + len(self)]
        if getattr(self, "emit_epoch_indices", False):
            return ((epoch, index) for index in indices)
        return iter(indices)


@dataclass(frozen=True)
class SourceSlotAssignment:
    source_index: int
    start_step: int
    end_step: int


@dataclass(frozen=True)
class DynamicSourceSlotPlan:
    assignments_by_slot: tuple[tuple[SourceSlotAssignment, ...], ...]
    dense_steps: int
    active_slot_steps: int
    source_refills: int

    @property
    def fill_ratio(self) -> float:
        capacity = len(self.assignments_by_slot) * int(self.dense_steps)
        return float(self.active_slot_steps) / float(capacity) if capacity > 0 else 0.0


def _ceil_to_cadence(step: int, cadence: int) -> int:
    return int(math.ceil(int(step) / int(cadence)) * int(cadence))


def dynamic_refill_makespan_from_lengths(
    lengths: list[int], *, slot_count: int, semantic_cadence: int
) -> int:
    slots = int(slot_count)
    cadence = int(semantic_cadence)
    if slots <= 0 or cadence <= 0 or len(lengths) < slots:
        raise ValueError("Invalid dynamic-refill length geometry")
    ordered = sorted((int(value) for value in lengths), reverse=True)
    ends = ordered[:slots]
    for length in ordered[slots:]:
        slot = min(range(slots), key=lambda index: (_ceil_to_cadence(ends[index], cadence), index))
        ends[slot] = _ceil_to_cadence(ends[slot], cadence) + length
    return max(ends)


def _semantic_token_geometry(source: dict[str, Any]) -> tuple[dict[int, int], dict[int, int]]:
    widths: dict[int, int] = {}
    past: dict[int, int] = {}
    token_count = 0
    for offset, step in enumerate(source.get("steps", ())):
        if not bool(step.get("update_semantic_cache", False)):
            continue
        input_ids = step.get("stream_input_ids")
        attention = step.get("stream_attention_mask")
        width = 1 if input_ids is None else int(torch.as_tensor(input_ids).numel())
        valid = width if attention is None else int(torch.as_tensor(attention).sum().item())
        if width <= 0 or valid <= 0 or valid > width:
            raise RuntimeError(
                f"Invalid source-local Qwen token geometry: source={source.get('source_id')} offset={offset} width={width} valid={valid}"
            )
        widths[offset] = width
        past[offset] = token_count
        token_count += valid
    return (widths, past)


def build_dynamic_source_slot_plan(
    sources: list[dict[str, Any]],
    *,
    slot_count: int,
    semantic_cadence: int,
    max_context_tokens: int = 0,
    context_reserve_tokens: int = 128,
) -> DynamicSourceSlotPlan:
    slots = int(slot_count)
    cadence = int(semantic_cadence)
    if slots <= 0 or cadence <= 0:
        raise ValueError("Dynamic source slots and cadence must be positive")
    if len(sources) < slots:
        raise ValueError(
            f"Dynamic source scheduling needs at least one source per slot: source_count={len(sources)} slots={slots}"
        )
    lengths = [int(len(source.get("steps", ()))) for source in sources]
    if any((length <= 0 for length in lengths)):
        raise ValueError("Every dynamic source must contain at least one step")
    order = sorted(
        range(len(sources)),
        key=lambda index: (-lengths[index], str(sources[index].get("source_id", ""))),
    )
    geometry = [_semantic_token_geometry(source) for source in sources]
    assignments: list[list[SourceSlotAssignment]] = [[] for _ in range(slots)]
    active: list[SourceSlotAssignment | None] = [None] * slots
    queue_offset = 0

    def assign(slot: int, source_index: int, start: int) -> None:
        assignment = SourceSlotAssignment(
            source_index=int(source_index),
            start_step=int(start),
            end_step=int(start) + lengths[source_index],
        )
        assignments[slot].append(assignment)
        active[slot] = assignment

    for slot in range(slots):
        assign(slot, order[queue_offset], 0)
        queue_offset += 1
    boundary = 0
    while queue_offset < len(order):
        boundary += cadence
        for slot, assignment in enumerate(active):
            if assignment is not None and assignment.end_step <= boundary:
                active[slot] = None
        empty_slots = [slot for (slot, assignment) in enumerate(active) if assignment is None]
        if not empty_slots:
            continue
        continuing_geometry = []
        for assignment in active:
            if assignment is None:
                continue
            local_offset = boundary - assignment.start_step
            if local_offset >= assignment.end_step - assignment.start_step:
                continue
            (widths, past) = geometry[assignment.source_index]
            if local_offset not in widths:
                raise RuntimeError(
                    f"A dynamic slot lost the shared Qwen cadence: source={sources[assignment.source_index].get('source_id')} local_offset={local_offset} cadence={cadence}"
                )
            continuing_geometry.append((past[local_offset], widths[local_offset]))
        for slot in empty_slots:
            if queue_offset >= len(order):
                break
            source_index = order[queue_offset]
            (first_widths, first_past) = geometry[source_index]
            if 0 not in first_widths or first_past.get(0, -1) != 0:
                raise RuntimeError(
                    f"A replacement source must begin with one Qwen prompt: source={sources[source_index].get('source_id')}"
                )
            candidate_geometry = [*continuing_geometry, (0, first_widths[0])]
            required = max((value[0] for value in candidate_geometry)) + max(
                (value[1] for value in candidate_geometry)
            )
            if int(max_context_tokens) > 0:
                required += int(context_reserve_tokens)
            if (
                int(max_context_tokens) > 0
                and required > int(max_context_tokens)
                and continuing_geometry
            ):
                break
            if int(max_context_tokens) > 0 and required > int(max_context_tokens):
                raise RuntimeError(
                    f"A source cannot fit even in an empty recycled Qwen slot: source={sources[source_index].get('source_id')} required={required} limit={max_context_tokens}"
                )
            assign(slot, source_index, boundary)
            continuing_geometry.append((0, first_widths[0]))
            queue_offset += 1
    dense_steps = max(
        (assignment.end_step for slot_assignments in assignments for assignment in slot_assignments)
    )
    return DynamicSourceSlotPlan(
        assignments_by_slot=tuple((tuple(slot_assignments) for slot_assignments in assignments)),
        dense_steps=int(dense_steps),
        active_slot_steps=sum(lengths),
        source_refills=max(len(sources) - slots, 0),
    )


def active_source_schedule_offsets(
    plan: DynamicSourceSlotPlan, global_steps: int, *, device: torch.device, distributed: bool
) -> list[int]:
    changes = torch.zeros(int(global_steps) + 1, dtype=torch.int64)
    for assignments in plan.assignments_by_slot:
        for assignment in assignments:
            if not 0 <= assignment.start_step < assignment.end_step <= global_steps:
                raise ValueError("Source assignment is outside the global timeline")
            changes[assignment.start_step] += 1
            changes[assignment.end_step] -= 1
    occupied = (changes[:-1].cumsum(0) > 0).to(device=device, dtype=torch.int32)
    if distributed:
        dist.all_reduce(occupied, op=dist.ReduceOp.MAX)
    offsets = occupied.cpu().nonzero(as_tuple=True)[0].tolist()
    if not offsets:
        raise RuntimeError("Source arena contains no active training windows")
    return offsets


class SourceBatchingLoader:
    def __init__(
        self,
        source_loader,
        *,
        batch_size: int,
        length_lookahead_batches: int = 1,
        dynamic_source_refill: bool = False,
        prefetch_source_batches: bool = False,
    ) -> None:
        self.source_loader = source_loader
        self.batch_size = max(int(batch_size), 1)
        self.length_lookahead_batches = max(int(length_lookahead_batches), 1)
        self.dynamic_source_refill = bool(dynamic_source_refill)
        self.prefetch_source_batches = bool(prefetch_source_batches)
        self._active_prefetch_iterator = None
        self.bootstrap_completed = False

    def __len__(self) -> int:
        source_count = len(self.source_loader)
        if source_count % self.batch_size:
            raise RuntimeError(
                f"Prepared source loader is not divisible by the requested batch: sources={source_count} batch={self.batch_size}"
            )
        source_batches = source_count // self.batch_size
        if not self.dynamic_source_refill:
            return source_batches
        if self.bootstrap_completed or source_batches <= self.length_lookahead_batches:
            return math.ceil(source_batches / self.length_lookahead_batches)
        return 1 + math.ceil((source_batches - 1) / self.length_lookahead_batches)

    def _exact_length_batches(self, sources: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        if len(sources) % self.batch_size:
            raise RuntimeError(
                f"Exact source bucket ended inside an optimizer batch: sources={len(sources)} batch={self.batch_size}"
            )
        if self.length_lookahead_batches == 1:
            return [
                sources[offset : offset + self.batch_size]
                for offset in range(0, len(sources), self.batch_size)
            ]
        ordered = sorted(
            sources,
            key=lambda source: (len(source.get("steps", ())), str(source.get("source_id", ""))),
        )
        return [
            ordered[offset : offset + self.batch_size]
            for offset in range(0, len(ordered), self.batch_size)
        ]

    def __iter__(self):
        if not self.prefetch_source_batches:
            return self._iter_batches()
        from movens_live.training.stage2_replay import cpu_lookahead

        self.close()
        singleton_iterator = iter(self.source_loader)
        batch_iterator = self._iter_batches(singleton_iterator)

        def prefetch():
            exhausted = object()
            with cpu_lookahead(
                itertools.count(), lambda _: next(batch_iterator, exhausted)
            ) as batches:
                for batch in batches:
                    if batch is exhausted:
                        break
                    yield batch

        self._active_prefetch_iterator = prefetch()
        return self._active_prefetch_iterator

    def close(self):
        if self._active_prefetch_iterator is not None:
            self._active_prefetch_iterator.close()
            self._active_prefetch_iterator = None

    def _iter_batches(self, singleton_iterator=None):
        buffered: list[dict[str, Any]] = []
        lookahead_sources = self.batch_size * self.length_lookahead_batches
        source_batches = len(self.source_loader) // self.batch_size
        bootstrap_first_batch = (
            self.dynamic_source_refill
            and (not self.bootstrap_completed)
            and (source_batches > self.length_lookahead_batches)
        )
        for singleton in self.source_loader if singleton_iterator is None else singleton_iterator:
            sources = singleton.get("sources")
            if not isinstance(sources, list) or len(sources) != 1:
                raise RuntimeError(
                    f"Parallel source construction requires singleton loader batches, got {type(sources).__name__} length={(len(sources) if isinstance(sources, list) else 'n/a')}"
                )
            incoming = sources[0]
            incoming_modality = str(incoming.get("source_modality", "audio_action"))
            if (
                buffered
                and str(buffered[0].get("source_modality", "audio_action")) != incoming_modality
            ):
                if len(buffered) % self.batch_size:
                    raise RuntimeError("A modality boundary split an MOVENS source batch")
                if self.dynamic_source_refill:
                    yield {
                        "sources": list(buffered),
                        "source_slot_capacity": self.batch_size,
                        "dynamic_source_refill": len(buffered) > self.batch_size,
                    }
                else:
                    for exact_batch in self._exact_length_batches(buffered):
                        yield {"sources": exact_batch}
                buffered = []
            buffered.append(incoming)
            if bootstrap_first_batch and len(buffered) == self.batch_size:
                yield {"sources": list(buffered)}
                buffered = []
                bootstrap_first_batch = False
                continue
            if len(buffered) == lookahead_sources:
                if self.dynamic_source_refill:
                    yield {
                        "sources": list(buffered),
                        "source_slot_capacity": self.batch_size,
                        "dynamic_source_refill": True,
                    }
                else:
                    for exact_batch in self._exact_length_batches(buffered):
                        yield {"sources": exact_batch}
                buffered = []
        if buffered:
            if self.dynamic_source_refill:
                yield {
                    "sources": list(buffered),
                    "source_slot_capacity": self.batch_size,
                    "dynamic_source_refill": len(buffered) > self.batch_size,
                }
            else:
                for exact_batch in self._exact_length_batches(buffered):
                    yield {"sources": exact_batch}


def _shutdown_persistent_dataloader_workers(loader: Any) -> None:
    pending = [loader]
    visited: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in visited:
            continue
        visited.add(id(current))
        if isinstance(current, SourceBatchingLoader):
            current.close()
        for attribute in ("source_loader", "base_dataloader"):
            nested = getattr(current, attribute, None)
            if nested is not None:
                pending.append(nested)
        iterator = getattr(current, "_iterator", None)
        shutdown = getattr(iterator, "_shutdown_workers", None)
        if callable(shutdown):
            shutdown()
        if hasattr(current, "_iterator"):
            current._iterator = None


def average_full_duplex_gradients(
    parameters, *, world_size: int, bucket_cap_mb: float = 64.0
) -> None:
    world_size = int(world_size)
    if world_size <= 1:
        return
    if not dist.is_initialized():
        raise RuntimeError("Manual full-duplex gradient sync requires torch.distributed")
    bucket_cap_bytes = max(int(float(bucket_cap_mb) * 1024 * 1024), 1)
    buckets: dict[tuple[torch.device, torch.dtype], list[torch.nn.Parameter]] = {}
    bucket_bytes: dict[tuple[torch.device, torch.dtype], int] = {}

    def flush(key: tuple[torch.device, torch.dtype]) -> None:
        bucket = buckets.get(key, [])
        if not bucket:
            return
        grads = [
            parameter.grad.detach() if parameter.grad is not None else torch.zeros_like(parameter)
            for parameter in bucket
        ]
        flat = torch.cat([gradient.reshape(-1) for gradient in grads])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(float(world_size))
        offset = 0
        with torch.no_grad():
            for parameter in bucket:
                count = parameter.numel()
                averaged = flat[offset : offset + count].view_as(parameter)
                if parameter.grad is None:
                    parameter.grad = averaged.clone()
                else:
                    parameter.grad.copy_(averaged)
                offset += count
        buckets[key] = []
        bucket_bytes[key] = 0

    for parameter in parameters:
        if not parameter.requires_grad:
            continue
        key = (parameter.device, parameter.dtype)
        parameter_bytes = parameter.numel() * parameter.element_size()
        if bucket_bytes.get(key, 0) and bucket_bytes[key] + parameter_bytes > bucket_cap_bytes:
            flush(key)
        buckets.setdefault(key, []).append(parameter)
        bucket_bytes[key] = bucket_bytes.get(key, 0) + parameter_bytes
    for key in list(buckets):
        flush(key)


def _all_reduce_sum_copy(local_value: torch.Tensor, *, distributed: bool) -> torch.Tensor:
    global_value = local_value.detach().clone()
    if distributed:
        dist.all_reduce(global_value, op=dist.ReduceOp.SUM)
    return global_value


class FullDuplexTrainer(FlowMatchingTrainer):
    requires_manual_ddp_sync = True
    ddp_find_unused_parameters = True

    @property
    def run_name(self) -> str:
        run_name = f"movens.gpus{overwatch.world_size()}.{self.timestamp}"
        if int(getattr(getattr(self.cfg, "train", None), "stage", 0)):
            run_name = (
                f"movens.s{self.train_cfg.stage}.gpus{overwatch.world_size()}.{self.timestamp}"
            )
        if self.cfg.debug:
            run_name = f"debug-{run_name}"
        return run_name

    def log(self, metrics: dict[str, Any], start_time=None) -> None:
        verbose = os.environ.get("MOVENS_WANDB_VERBOSE_METRICS", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        payload = (
            metrics
            if verbose
            else {
                name: value
                for (name, value) in metrics.items()
                if name in _MOVENS_COMPACT_WANDB_METRICS
                or name
                in {
                    "train/training_stage",
                    "train/sample_fraction_motion",
                    "train/sample_fraction_transition",
                    "train/sample_fraction_stationary",
                    "train/loss_action_transition",
                    "train/loss_action_stationary",
                    "train/replay_build_seconds",
                    "train/optimizer_step_wall_seconds",
                    "train/lr_qwen",
                    "train/grad_norm",
                }
            }
        )
        if payload:
            super().log(payload, start_time=start_time)
            if getattr(self.accelerator, "is_main_process", False):
                from movens_live.runtime.local_metrics import append_metrics

                append_metrics(self.project_dir, self.global_step, payload)

    def init_models(self):
        vlm_model = self.init_vlm_models()
        if bool(getattr(self.model_cfg, "speech_visual_qa_enabled", False)):
            from movens_live.models.movens import MovensLive

            model_class = MovensLive
        else:
            model_class = MotionBranch
        self.model = model_class(model_cfg=self.model_cfg, vlm_model=vlm_model)
        self.model.vlm_processor = self.vlm_processor
        if getattr(self.model, "qa_model", None) is not None:
            if int(self.train_cfg.stage) != 0 or float(self.train_cfg.speech_qa_loss_weight) <= 0:
                raise ValueError(
                    "Independent QA training requires stage=0 and positive speech_qa_loss_weight"
                )
        if bool(getattr(self.train_cfg, "full_source_gradient_checkpointing", True)):
            self.model.enable_full_source_gradient_checkpointing()
        if self.train_cfg.data_parallel == "deepspeed":
            self.model.config = vlm_model.config if vlm_model is not None else self._vlm_config
        qwen_streaming = bool(getattr(self.model_cfg, "streaming_qwen_enabled", False))
        if not qwen_streaming:
            raise ValueError("Movens-Live formal training requires streaming_qwen_enabled=True")
        if self.model.vlm_model is None:
            raise ValueError(
                "Movens-Live requires the online Qwen backbone; MOVENS_SKIP_VLM_MODEL must be disabled"
            )
        if not bool(self.model_cfg.tune_vlm):
            raise ValueError(
                "Movens-Live formal ablation requires tune_vlm=True so the selected Qwen decoder layers can adapt"
            )
        if bool(self.model_cfg.gradient_checkpointing):
            raise ValueError(
                "Qwen gradient checkpointing disables use_cache in Transformers. Set model.gradient_checkpointing=False; Movens-Live bounds the Qwen graph with qwen_kv_gradient_horizon_windows instead."
            )
        qwen = self.model.vlm_model
        if hasattr(qwen, "gradient_checkpointing_disable"):
            qwen.gradient_checkpointing_disable()
        if hasattr(qwen, "config"):
            qwen.config.use_cache = True
        for parameter in qwen.parameters():
            parameter.requires_grad = False
        text_model = getattr(qwen, "model", None)
        layers = getattr(text_model, "layers", None)
        if text_model is None or layers is None:
            raise ValueError("Movens-Live expects Qwen2.5-Omni thinker.model.layers")
        trainable_last_layers = int(
            getattr(self.model_cfg, "streaming_qwen_trainable_last_layers", 2)
        )
        if trainable_last_layers <= 0 or trainable_last_layers > len(layers):
            raise ValueError(
                f"streaming_qwen_trainable_last_layers must be within [1,{len(layers)}], got {trainable_last_layers}"
            )
        for layer in layers[-trainable_last_layers:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
        train_final_norm = bool(getattr(self.model_cfg, "streaming_qwen_train_final_norm", True))
        final_norm = getattr(text_model, "norm", None)
        if train_final_norm:
            if final_norm is None:
                raise ValueError("Qwen thinker text model has no final norm")
            for parameter in final_norm.parameters():
                parameter.requires_grad = True
        self.model.configure_streaming_qwen_train_mode(
            trainable_last_layers=trainable_last_layers, train_final_norm=train_final_norm
        )
        if self.model.vlm_model.audio_tower.training:
            raise RuntimeError("Frozen Qwen audio tower must remain in eval mode")
        if any((layer.training for layer in layers[:-trainable_last_layers])):
            raise RuntimeError("Frozen Qwen decoder prefix must remain in eval mode")
        if not all((layer.training for layer in layers[-trainable_last_layers:])):
            raise RuntimeError("Trainable Qwen decoder tail must be in train mode")
        from movens_live.training.staged_full_duplex import configure_stage

        configure_stage(self)
        qwen_trainable = sum(
            (parameter.numel() for parameter in qwen.parameters() if parameter.requires_grad)
        )
        total_trainable = sum(
            (parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad)
        )
        action_trainable = total_trainable - qwen_trainable
        self._movens_trainable_counts = {
            "total": int(total_trainable),
            "qwen": int(qwen_trainable),
            "action": int(action_trainable),
        }
        overwatch.info(
            f"Movens-Live trainable parameters: {total_trainable:,}; motion/control={action_trainable:,}; Qwen tail={qwen_trainable:,}"
        )

    def create_datasets(self):
        (train_dataset, val_dataset) = super().create_datasets()
        train_raw = getattr(train_dataset, "raw_dataset", train_dataset)
        val_raw = getattr(val_dataset, "raw_dataset", val_dataset)
        train_sources = {str(record["filename"]) for record in getattr(train_raw, "records", ())}
        val_sources = {str(record["filename"]) for record in getattr(val_raw, "records", ())}
        overlap = train_sources.intersection(val_sources)
        if overlap:
            raise RuntimeError(
                f"Train/eval source leakage detected before DataLoader build: count={len(overlap)} first={sorted(overlap)[:5]}"
            )
        overwatch.info(
            f"Source-disjoint split verified: train={len(train_sources):,} eval={len(val_sources):,} overlap=0"
        )
        return (train_dataset, val_dataset)

    def create_dataloaders(self, train_dataset, val_dataset):
        self._speech_val_dataset = getattr(val_dataset, "speech_dataset", None)
        data_rank = int(os.environ.get("RANK", "0"))
        generator = torch.Generator()
        generator.manual_seed(int(self.cfg.seed or 42) + data_rank * 1000003)
        pin_memory = os.environ.get("MOVENS_DATALOADER_PIN_MEMORY", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        train_workers = max(int(self.train_cfg.num_workers), 0)
        val_workers_cfg = self.train_cfg.val_num_workers
        val_workers = max(int(val_workers_cfg), 0) if val_workers_cfg is not None else 0

        def loader_kwargs(
            workers: int, local_batch_size: int, *, queued_batches: int = 2
        ) -> dict[str, Any]:
            output: dict[str, Any] = {
                "num_workers": workers,
                "pin_memory": pin_memory,
                "persistent_workers": workers > 0,
                "worker_init_fn": worker_init_fn,
                "collate_fn": _source_collator,
            }
            if workers > 0:
                output["multiprocessing_context"] = multiprocessing.get_context()
                output["prefetch_factor"] = _source_prefetch_factor(
                    workers=workers,
                    local_source_batch=local_batch_size,
                    queued_batches=queued_batches,
                )
            return output

        train_batch_size = self._source_batch_size()
        length_lookahead_batches = int(self.train_cfg.source_length_lookahead_batches)
        if int(getattr(self.train_cfg, "stage", 0)) == 2:
            length_lookahead_batches = 1
        train_loader_kwargs = loader_kwargs(
            train_workers, train_batch_size, queued_batches=length_lookahead_batches
        )
        if int(getattr(self.train_cfg, "stage", 0)) == 2:
            train_loader_kwargs["pin_memory"] = False
        train_prefetch_factor = int(train_loader_kwargs.get("prefetch_factor", 0))
        train_prefetch_capacity = train_workers * train_prefetch_factor
        overwatch.info(
            f"Full-duplex source prefetch: workers={train_workers} factor={train_prefetch_factor} capacity={train_prefetch_capacity} sources local_batch={train_batch_size} queued_batches={train_prefetch_capacity / max(train_batch_size, 1):.2f} exact_length_lookahead={length_lookahead_batches} batches bootstrap={('one_batch' if bool(getattr(self.train_cfg, 'dynamic_source_refill', True)) else 'disabled')}"
        )
        if train_workers > 0 and train_prefetch_capacity < train_batch_size:
            overwatch.warning(
                "Full-duplex source prefetch cannot hold one local batch; GPU data stalls are likely. Increase workers or MOVENS_DATALOADER_PREFETCH_FACTOR."
            )
        from movens_live.training.stage2_replay import single_pass_enabled, SinglePassSources

        finite_pass = single_pass_enabled(self.train_cfg)
        self.train_sampler = SourceLengthGroupedSampler(
            train_dataset,
            world_size=max(int(os.environ.get("WORLD_SIZE", "1")), 1),
            batch_size=int(os.environ.get("MOVENS_SOURCE_ORDER_BATCH_SIZE", train_batch_size)),
            optimizer_accumulation_groups=int(self.train_cfg.source_accumulation_groups),
            seed=int(self.cfg.seed or 42),
            single_pass=finite_pass,
        )
        self.train_sampler.execution_batch_size = train_batch_size
        from movens_live.training.source_cursor import cursor_eligible, IndexedSourceDataset

        self._source_cursor_enabled = cursor_eligible(train_dataset, self.train_cfg)
        if self._source_cursor_enabled:
            self.train_sampler.emit_epoch_indices = True
        source_dataset = (
            SinglePassSources(train_dataset, int(self.cfg.seed or 42))
            if finite_pass
            else IndexedSourceDataset(train_dataset, int(self.cfg.seed or 42))
            if self._source_cursor_enabled
            else train_dataset
        )
        self.train_dataloader = DataLoader(
            source_dataset,
            batch_size=1,
            sampler=self.train_sampler,
            drop_last=True,
            generator=generator,
            **train_loader_kwargs,
        )
        val_loader_kwargs = loader_kwargs(val_workers, int(self.train_cfg.val_batch_size))
        if val_workers > 0:
            val_loader_kwargs["prefetch_factor"] = 1
        self._cpu_val_loader_kwargs = dict(val_loader_kwargs)
        self.val_dataloader = DataLoader(
            val_dataset,
            batch_size=int(self.train_cfg.val_batch_size),
            shuffle=False,
            drop_last=False,
            **val_loader_kwargs,
        )
        return (self.train_dataloader, self.val_dataloader)

    def prepare(self, accelerator):
        from accelerate.data_loader import BatchSamplerShard

        val_loader = self.val_dataloader
        rank = int(accelerator.process_index)
        world = int(accelerator.num_processes)
        shard = BatchSamplerShard(
            val_loader.batch_sampler,
            num_processes=world,
            process_index=rank,
            split_batches=accelerator.split_batches,
            even_batches=accelerator.even_batches,
        )
        budget = _local_validation_batch_budget(int(self.train_cfg.val_num_batches), world)
        local_batch = max(
            int(self.train_cfg.val_batch_size) // (world if accelerator.split_batches else 1), 1
        )
        batches = (
            list(itertools.islice(shard, math.ceil(budget / local_batch)))
            if budget >= 0
            else list(shard)
        )
        generator = torch.Generator().manual_seed(int(self.cfg.seed or 42) + 7919 + rank)
        self._cpu_val_dataloader = DataLoader(
            val_loader.dataset,
            batch_sampler=batches,
            generator=generator,
            **self._cpu_val_loader_kwargs,
        )
        self._full_duplex_eval_prefetch = None
        offline_cpu_sources = (
            bool(os.environ.get("MOVENS_PUBLISHED_VISION_ROOT"))
            and int(getattr(self.train_cfg, "stage", 0)) == 0
        )
        if int(getattr(self.train_cfg, "stage", 0)) == 2 or offline_cpu_sources:
            self.train_dataloader = accelerator.prepare(
                self.train_dataloader, device_placement=[False]
            )
        prepared_source_loader = super().prepare(accelerator)
        if os.environ.get("MOVENS_PUBLISHED_VISION_ROOT"):
            from movens_live.data.offline_vision import offload_frozen_vision

            self._offline_vision_released_bytes = offload_frozen_vision(
                accelerator.unwrap_model(self.model)
            )
        if os.environ.get("MOVENS_PUBLISHED_AUDIO_ROOT"):
            from movens_live.data.offline_audio import offload_frozen_audio

            self._offline_audio_released_bytes = offload_frozen_audio(
                accelerator.unwrap_model(self.model)
            )
        self._register_movens_delta_checkpoint_hooks(accelerator)
        self._prepared_source_loader = prepared_source_loader
        prefetch_sources = (
            (
                self.single_pass_training
                or (
                    offline_cpu_sources and os.environ.get("MOVENS_CPU_SOURCE_PREFETCH", "1") != "0"
                )
            )
            and bool(getattr(self.train_cfg, "stage2_data_prefetch", True))
            and (int(self.train_cfg.num_workers) > 0)
        )
        self._cpu_source_prefetch_enabled = prefetch_sources
        self.train_dataloader = SourceBatchingLoader(
            prepared_source_loader.base_dataloader if prefetch_sources else prepared_source_loader,
            batch_size=self._source_batch_size(),
            length_lookahead_batches=int(self.train_cfg.source_length_lookahead_batches)
            if int(getattr(self.train_cfg, "stage", 0)) != 2
            else 1,
            dynamic_source_refill=bool(getattr(self.train_cfg, "dynamic_source_refill", True))
            and int(getattr(self.train_cfg, "stage", 0)) != 2,
            prefetch_source_batches=prefetch_sources,
        )
        self._source_cursor = None
        if getattr(self, "_source_cursor_enabled", False):
            from movens_live.training.source_cursor import CommittedSourceCursor

            self._source_cursor = CommittedSourceCursor(
                self.train_sampler, self.train_dataloader, rank, run=self.project_dir
            )
        return self.train_dataloader

    def next_epoch(self, epoch):
        super().next_epoch(epoch)
        cursor = getattr(self, "_source_cursor", None)
        if cursor is not None:
            cursor.enter_epoch(epoch)

    def _source_batch_size(self):
        if int(getattr(getattr(self, "train_cfg", None), "stage", 0)) == 2:
            return int(self.train_cfg.stage2_source_batch_size)
        return int(self.train_cfg.train_batch_size)

    @property
    def single_pass_training(self):
        from movens_live.training.stage2_replay import single_pass_enabled

        return single_pass_enabled(self.train_cfg)

    @property
    def training_data_exhausted(self):
        if not self.single_pass_training:
            return False
        return (
            int(getattr(self, "_stage2_completed_groups", 0))
            >= self.train_sampler.usable_size // self.train_sampler.group_size
        )

    def _stage2_data_cursor(self):
        if not self.single_pass_training:
            return None
        sampler = self.train_sampler
        if not hasattr(sampler, "_single_pass_order_sha256"):
            import hashlib

            sampler._single_pass_order_sha256 = hashlib.sha256(
                ",".join(map(str, sampler._ordered_indices(0))).encode()
            ).hexdigest()
        return dict(
            completed_groups=int(getattr(self, "_stage2_completed_groups", 0)),
            dataset_size=len(sampler.dataset),
            seed=sampler.seed,
            world_size=sampler.world_size,
            group_size=sampler.group_size,
            order_sha256=sampler._single_pass_order_sha256,
            total_groups=sampler.usable_size // sampler.group_size,
        )

    def _restore_stage2_data_cursor(self, saved):
        active = self._stage2_data_cursor()
        if not isinstance(saved, dict) or any(
            (saved.get(k) != v for (k, v) in active.items() if k != "completed_groups")
        ):
            raise RuntimeError(
                "Single-pass resume requires the same saved source order/seed/world/pool"
            )
        completed = saved.get("completed_groups")
        if not isinstance(completed, int) or not 0 <= completed <= active["total_groups"]:
            raise RuntimeError("Invalid single-pass source cursor")
        self._stage2_completed_groups = completed
        self.train_sampler.completed_groups = completed

    def finalize(self):
        cpu_prefetch = getattr(self, "_full_duplex_eval_prefetch", None)
        if cpu_prefetch is not None:
            cpu_prefetch.close()
        loaders: list[Any] = [
            getattr(self, "_cpu_val_dataloader", None),
            getattr(self, "train_dataloader", None),
            getattr(self, "_prepared_source_loader", None),
        ]
        val_loader = getattr(self, "val_dataloader", None)
        if isinstance(val_loader, dict):
            loaders.extend(val_loader.values())
        else:
            loaders.append(val_loader)
        for loader in loaders:
            _shutdown_persistent_dataloader_workers(loader)

    @staticmethod
    def _movens_delta_keys(model: MotionBranch) -> set[str]:
        cfg = getattr(model, "_staged_model_cfg", None)
        if cfg is None:
            trainable_qwen = {
                name
                for (name, p) in model.named_parameters()
                if name.startswith("vlm_model.") and p.requires_grad
            }
        else:
            layers = model.vlm_model.model.layers
            last = int(cfg.streaming_qwen_trainable_last_layers)
            trainable_qwen = {
                name
                for (name, _) in model.named_parameters()
                if any(
                    (
                        name.startswith(f"vlm_model.model.layers.{i}.")
                        for i in range(len(layers) - last, len(layers))
                    )
                )
                or (
                    cfg.streaming_qwen_train_final_norm and name.startswith("vlm_model.model.norm.")
                )
            }
        qa = getattr(model, "qa_model", None)
        qa_delta = set() if qa is None else {"qa_model." + k for k in qa.delta_keys}
        return {
            name
            for name in model.state_dict()
            if name in qa_delta
            or (
                not name.startswith("qa_model.")
                and (not name.startswith("vlm_model.") or name in trainable_qwen)
            )
        }

    def _build_movens_checkpoint_contract(
        self, *, semantics_version, stationary_root_height_loss_weight
    ):
        return {
            "format": "movens_live_v1",
            "model": self.model_cfg.model_dump(),
            "normalization": self.data_cfg.transform.field.model_dump(),
            "motion_fps": 50,
            "packet_seconds": 0.4,
        }

    def _movens_checkpoint_contract(self) -> dict[str, Any]:
        cached = getattr(self, "_movens_contract_cache", None)
        if cached is not None:
            return cached
        contract = self._build_movens_checkpoint_contract(
            semantics_version=24,
            stationary_root_height_loss_weight=self.train_cfg.stationary_root_height_loss_weight,
        )
        self._movens_contract_cache = contract
        return contract

    def _register_movens_delta_checkpoint_hooks(self, accelerator) -> None:
        if bool(getattr(self, "_movens_checkpoint_hooks_registered", False)):
            return
        if not hasattr(accelerator, "register_save_state_pre_hook") or not hasattr(
            accelerator, "register_load_state_pre_hook"
        ):
            raise RuntimeError(
                "Installed Accelerate does not support state pre-hooks required for compact Movens-Live checkpoints"
            )

        def save_delta(models, weights, output_dir) -> None:
            from movens_live.training.sharded_adamw import consolidate_for_checkpoint

            consolidate_for_checkpoint(self.optimizer, output_dir)
            from movens_live.training.staged_full_duplex import stage_recipe

            if len(models) != 1 or len(weights) != 1:
                raise RuntimeError("Movens-Live compact checkpoint expects exactly one model")
            unwrapped = accelerator.unwrap_model(models[0])
            if not isinstance(unwrapped, MotionBranch):
                raise TypeError(f"Expected MotionBranch, got {type(unwrapped).__name__}")
            expected = self._movens_delta_keys(unwrapped)
            full_state = weights.pop()
            missing = expected.difference(full_state)
            if missing:
                raise RuntimeError(
                    f"Cannot build Movens-Live delta checkpoint; missing model keys: {sorted(missing)}"
                )
            if accelerator.is_main_process:
                from safetensors.torch import save_file

                delta = {
                    key: full_state[key].detach().cpu().contiguous() for key in sorted(expected)
                }
                save_file(
                    delta,
                    os.path.join(output_dir, "model.safetensors"),
                    metadata={
                        "format": "movens_qwen_serial_delta_v1",
                        "base_model": str(self.model_cfg.model_name_or_path),
                    },
                )
                with open(
                    os.path.join(output_dir, "movens_fused_delta_manifest.json"),
                    "w",
                    encoding="utf-8",
                ) as handle:
                    json.dump(
                        {
                            "format": "movens_qwen_serial_delta_v1",
                            "contract": self._movens_checkpoint_contract(),
                            "stage_recipe": stage_recipe(self.train_cfg),
                            "tensor_count": len(delta),
                            "qwen_trainable_last_layers": int(
                                self.model_cfg.streaming_qwen_trainable_last_layers
                            ),
                            "qwen_train_final_norm": bool(
                                self.model_cfg.streaming_qwen_train_final_norm
                            ),
                        },
                        handle,
                        indent=2,
                    )

        def load_delta(models, input_dir) -> None:
            if len(models) != 1:
                raise RuntimeError("Movens-Live compact resume expects exactly one model")
            wrapped = models.pop()
            unwrapped = accelerator.unwrap_model(wrapped)
            if not isinstance(unwrapped, MotionBranch):
                raise TypeError(f"Expected MotionBranch, got {type(unwrapped).__name__}")
            from safetensors.torch import load_file

            delta_path = os.path.join(input_dir, "model.safetensors")
            manifest_path = os.path.join(input_dir, "movens_fused_delta_manifest.json")
            if not os.path.isfile(delta_path) or not os.path.isfile(manifest_path):
                raise FileNotFoundError(
                    "Movens-Live checkpoint is missing model.safetensors or movens_fused_delta_manifest.json"
                )
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            from movens_live.training.staged_full_duplex import validate_resume_recipe

            validate_resume_recipe(manifest, self.train_cfg)
            if manifest.get("format") != "movens_qwen_serial_delta_v1":
                raise RuntimeError(
                    f"Unsupported Movens-Live delta format: {manifest.get('format')}"
                )
            if manifest.get("contract") != self._movens_checkpoint_contract():
                raise RuntimeError(
                    "Movens-Live delta contract differs from the active base/prompt/data/model/batch configuration"
                )
            delta = load_file(delta_path, device="cpu")
            expected = self._movens_delta_keys(unwrapped)
            if set(delta) != expected:
                raise RuntimeError(
                    f"Movens-Live delta/config mismatch: missing={sorted(expected.difference(delta))} unexpected={sorted(set(delta).difference(expected))}"
                )
            (_, unexpected) = unwrapped.load_state_dict(delta, strict=False)
            if unexpected:
                raise RuntimeError(f"Unexpected Movens-Live delta keys: {list(unexpected)}")

        accelerator.register_save_state_pre_hook(save_delta)
        accelerator.register_load_state_pre_hook(load_delta)
        self._movens_checkpoint_hooks_registered = True

    @property
    def task_run_name(self) -> str:
        if int(24) == 24:
            if float(getattr(self.train_cfg, "instruction_memory_loss_weight", 0.0)) > 0.0:
                return ".movens_audio_command.recency_memory_v24"
            return ".movens_audio_command.stationary_disfluency_v24"
        if int(24) == 23:
            return ".movens_audio_command.hesitation_pause_v23"
        if int(24) == 22:
            return ".movens_audio_command.semantic_control_duration_dist_v22"
        if int(24) == 21:
            return ".movens_audio_command.state_control_v21"
        if int(24) == 20:
            return ".movens_audio_command.interruption_v20"
        if int(24) == 19:
            return ".movens_audio_command.rtc_transition_v19"
        if int(24) == 18:
            return ".movens_audio_command.latest_instruction_v18"
        if int(24) == 17:
            return ".movens_audio_command.multiturn_voice_v17"
        if int(24) == 16:
            return ".movens_audio_command.qwen_kv_serial_control_multiturn_duration_v16"
        if int(24) == 15:
            return ".movens_audio_command.qwen_kv_serial_control_heading_dense_stride1_qwen_stride20_rtc_framewise_control_ground_multiturn_causal_listen_cross_window_smooth"
        if int(24) == 14:
            return ".movens_audio_command.qwen_kv_serial_control_heading_dense_stride1_qwen_stride20_rtc_framewise_control_ground_multiturn_causal_listen"
        if int(24) == 13:
            return ".movens_audio_command.qwen_kv_serial_control_heading_dense_stride1_qwen_stride20_rtc_framewise_control_ground_multiturn_session"
        if int(24) == 12:
            return ".movens_audio_command.qwen_kv_serial_control_heading_dense_stride1_qwen_stride20_rtc_framewise_control_ground"
        if int(24) == 11:
            return ".movens_audio_command.qwen_kv_serial_control_heading_dense_stride1_qwen_stride20_rtc_temporal_smooth"
        return ".movens_audio_command.qwen_kv_serial_control.dense_stride1_qwen_stride20_rtc"

    @property
    def global_train_batch_size(self) -> int:
        return (
            int(self.train_cfg.train_batch_size)
            * int(self.world_size)
            * int(self.train_cfg.source_accumulation_groups)
        )

    @property
    def num_steps_per_epoch(self) -> int:
        sampler = getattr(self, "train_sampler", None)
        if isinstance(sampler, SourceLengthGroupedSampler):
            ordered = sampler._ordered_indices(0)
            stage = int(getattr(self.train_cfg, "stage", 0))
            if stage:
                groups = [
                    ordered[i : i + sampler.group_size]
                    for i in range(0, len(ordered), sampler.group_size)
                ]
                if stage == 1:
                    return max(
                        1,
                        sum(
                            (
                                math.ceil(
                                    max((sampler.lengths[i] for i in group)) / ACTION_EXEC_FRAMES
                                )
                                for group in groups
                                if group
                            )
                        ),
                    )
                return max(
                    1,
                    sum(
                        (
                            math.ceil(
                                sum((sampler.lengths[i] for i in group if i >= 0))
                                / self.global_train_batch_size
                            )
                            for group in groups
                            if group
                        )
                    ),
                )
            accumulation = int(getattr(self.train_cfg, "dense_window_accumulation_steps", 1))
            if bool(getattr(self.train_cfg, "dynamic_source_refill", True)):
                lookahead = int(getattr(self.train_cfg, "source_length_lookahead_batches", 1))
                global_pool = sampler.micro_group_size * lookahead
                epoch_steps = 0
                for offset in range(0, len(ordered), global_pool):
                    pool = ordered[offset : offset + global_pool]
                    rank_makespans = []
                    for rank in range(sampler.world_size):
                        local = pool[rank :: sampler.world_size]
                        if len(local) < sampler.batch_size:
                            continue
                        rank_makespans.append(
                            dynamic_refill_makespan_from_lengths(
                                [sampler.lengths[index] for index in local],
                                slot_count=sampler.batch_size,
                                semantic_cadence=ACTION_EXEC_FRAMES,
                            )
                        )
                    if rank_makespans:
                        epoch_steps += math.ceil(max(rank_makespans) / accumulation)
                return max(epoch_steps, 1)
            return max(
                sum(
                    (
                        math.ceil(max((sampler.lengths[index] for index in group)) / accumulation)
                        for offset in range(0, len(ordered), sampler.group_size)
                        for group in [ordered[offset : offset + sampler.group_size]]
                    )
                ),
                1,
            )
        return super().num_steps_per_epoch

    @staticmethod
    def _as_tensor(value: Any) -> torch.Tensor:
        return value if isinstance(value, torch.Tensor) else torch.as_tensor(value)

    def _pack_instruction_text_targets(
        self,
        steps: list[dict[str, Any] | None],
        *,
        text_key: str,
        target_mask_key: str,
        slot_key: str | None,
        default_slot: str,
        require_duration_boundary: bool,
        context: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        semantics_version = int(24)
        if 24 not in {18, 19, 20, 21, 22, 23, 24}:
            return None
        missing = [
            (row_index, key)
            for (row_index, step) in enumerate(steps)
            if step is not None
            for key in (text_key, target_mask_key)
            if key not in step
        ]
        if missing:
            raise RuntimeError(
                f"Semantics v18-24 requires exact instruction-text supervision metadata for {context} on every real row: missing={missing}"
            )
        targets = [
            bool(step.get(target_mask_key, False)) if step is not None else False for step in steps
        ]
        for row_index, (step, target) in enumerate(zip(steps, targets)):
            if step is None or not target:
                continue
            if not bool(step.get("update_semantic_cache", False)):
                raise RuntimeError(
                    f"{context} supervision must occur on a real Qwen update: row={row_index}"
                )
            if require_duration_boundary and (
                not bool(step.get("motion_duration_target_mask", False))
            ):
                raise RuntimeError(
                    f"{context} and causal duration boundaries drifted: row={row_index}"
                )
            if not str(step.get(text_key, "")).strip():
                raise RuntimeError(f"{context} target row {row_index} has empty text")
            slot = str(step.get(slot_key, "")).strip() if slot_key is not None else default_slot
            if slot not in INSTRUCTION_RECENCY_SLOT_IDS:
                raise RuntimeError(
                    f"{context} target row {row_index} has invalid recency slot {slot!r}"
                )
        if not any(targets):
            return None
        query_ids_by_slot = dict(getattr(self, "_instruction_recency_query_ids", {}))
        requested_slots = {
            str(step.get(slot_key, "")).strip() if slot_key is not None else default_slot
            for (step, target) in zip(steps, targets)
            if step is not None and target
        }
        for slot in requested_slots:
            if slot in query_ids_by_slot:
                continue
            query_ids = tuple(
                (
                    int(value)
                    for value in self.tokenizer.encode(
                        INSTRUCTION_RECENCY_AUX_QUERIES[slot], add_special_tokens=False
                    )
                )
            )
            if not query_ids:
                raise RuntimeError(f"Instruction recency query tokenized to empty: {slot}")
            query_ids_by_slot[slot] = query_ids
        self._instruction_recency_query_ids = query_ids_by_slot
        eos_token_id = self.tokenizer.eos_token_id
        pad_token_id = self.tokenizer.pad_token_id
        if eos_token_id is None or pad_token_id is None:
            raise RuntimeError("Latest-instruction teacher forcing needs Qwen EOS and PAD ids")
        rows: list[list[int]] = []
        label_rows: list[list[int]] = []
        recency_ids: list[int] = []
        for step, target in zip(steps, targets):
            if target and step is not None:
                slot = str(step.get(slot_key, "")).strip() if slot_key is not None else default_slot
                query_ids = query_ids_by_slot[slot]
                target_ids = [
                    int(value)
                    for value in self.tokenizer.encode(
                        str(step[text_key]).strip(), add_special_tokens=False
                    )
                ]
                if not target_ids:
                    raise RuntimeError(f"{context} text tokenized to an empty target")
                sequence = [*query_ids, *target_ids, int(eos_token_id)]
                labels = [*[-100] * len(query_ids), *target_ids, int(eos_token_id)]
            else:
                sequence = []
                labels = []
                slot = default_slot
            rows.append(sequence)
            label_rows.append(labels)
            recency_ids.append(INSTRUCTION_RECENCY_SLOT_IDS[slot])
        max_tokens = max((len(row) for row in rows))
        input_ids = torch.full(
            (len(rows), max_tokens), int(pad_token_id), device=self.device, dtype=torch.long
        )
        attention_mask = torch.zeros_like(input_ids)
        labels = torch.full_like(input_ids, -100)
        for row_index, (sequence, row_labels) in enumerate(zip(rows, label_rows)):
            if not sequence:
                continue
            count = len(sequence)
            input_ids[row_index, :count] = torch.tensor(
                sequence, device=self.device, dtype=torch.long
            )
            attention_mask[row_index, :count] = 1
            labels[row_index, :count] = torch.tensor(
                row_labels, device=self.device, dtype=torch.long
            )
        return (
            input_ids,
            attention_mask,
            labels,
            torch.tensor(recency_ids, device=self.device, dtype=torch.long),
        )

    def _pack_latest_instruction_targets(
        self, steps: list[dict[str, Any] | None]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if int(getattr(getattr(self, "train_cfg", None), "stage", 0)) == 2:
            return None
        if (
            getattr(
                getattr(getattr(self, "cfg", None), "model", None),
                "instruction_memory_mode",
                "legacy",
            )
            == "relative_window"
        ):
            from movens_live.training.staged_full_duplex import pack_relative_targets

            return pack_relative_targets(self, steps, older=False)
        return self._pack_instruction_text_targets(
            steps,
            text_key="latest_instruction_text",
            target_mask_key="latest_instruction_target_mask",
            slot_key=None,
            default_slot="latest",
            require_duration_boundary=True,
            context="Latest-instruction",
        )

    def _pack_instruction_memory_targets(
        self, steps: list[dict[str, Any] | None]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if int(getattr(getattr(self, "train_cfg", None), "stage", 0)) == 2:
            return None
        if (
            getattr(
                getattr(getattr(self, "cfg", None), "model", None),
                "instruction_memory_mode",
                "legacy",
            )
            == "relative_window"
        ):
            from movens_live.training.staged_full_duplex import pack_relative_targets

            return pack_relative_targets(self, steps, older=True)
        if (
            float(getattr(getattr(self, "train_cfg", None), "instruction_memory_loss_weight", 0.0))
            <= 0.0
        ):
            return None
        return self._pack_instruction_text_targets(
            steps,
            text_key="instruction_memory_text",
            target_mask_key="instruction_memory_target_mask",
            slot_key="instruction_memory_slot",
            default_slot="previous",
            require_duration_boundary=True,
            context="Historical-instruction",
        )

    def _pack_stream_batch(
        self, steps: list[dict[str, Any] | None], *, device=None
    ) -> dict[str, torch.Tensor | None]:
        device = self.device if device is None else device
        template = next((step for step in steps if step is not None), None)
        if template is None:
            raise ValueError("Cannot pack a stream batch containing only padding")

        def stack_fixed(key: str, *, dtype: torch.dtype) -> torch.Tensor:
            template_value = self._as_tensor(template[key])
            rows = [
                torch.zeros_like(template_value) if step is None else self._as_tensor(step[key])
                for step in steps
            ]
            shapes = {tuple(value.shape) for value in rows}
            if len(shapes) != 1:
                raise ValueError(
                    f"Cannot parallelize stream field {key!r} with shapes={sorted(shapes)}"
                )
            return torch.stack(rows).to(device=device, dtype=dtype)

        duration_supervision_required = int(24) in {16, 17, 18, 19, 20, 21, 22, 23, 24}
        if duration_supervision_required:
            missing_duration_fields = [
                (row_index, key)
                for (row_index, step) in enumerate(steps)
                if step is not None
                for key in ("motion_duration_target_seconds", "motion_duration_target_mask")
                if key not in step
            ]
            if missing_duration_fields:
                raise RuntimeError(
                    f"Semantics v16-24 requires duration supervision on every real stream row; refusing the historical silent-zero fallback: missing={missing_duration_fields}"
                )
        state_aware_control_required = int(24) == 21
        if state_aware_control_required:
            missing_control_context = [
                (row_index, key)
                for (row_index, step) in enumerate(steps)
                if step is not None
                for key in ("control_progress", "previous_control_label")
                if key not in step
            ]
            if missing_control_context:
                raise RuntimeError(
                    f"Semantics v21 requires causal state-aware control metadata on every real stream row: missing={missing_control_context}"
                )
        output: dict[str, torch.Tensor | None] = {
            "actions": stack_fixed("actions", dtype=torch.float32),
            "actions_mask": stack_fixed("actions_mask", dtype=torch.float32),
            "states": stack_fixed("states", dtype=torch.float32),
            "progress": stack_fixed("progress", dtype=torch.float32),
            "future_progress": stack_fixed("future_progress", dtype=torch.float32),
            "control_progress": stack_fixed("control_progress", dtype=torch.float32)
            if state_aware_control_required
            or all(("control_progress" in step for step in steps if step is not None))
            else stack_fixed("progress", dtype=torch.float32),
            "previous_control_ids": torch.tensor(
                [
                    int(step.get("previous_control_label", 3)) if step is not None else 3
                    for step in steps
                ],
                device=device,
                dtype=torch.long,
            ),
            "motion_duration_target_seconds": torch.tensor(
                [
                    float(step.get("motion_duration_target_seconds", 0.0))
                    if step is not None
                    else 0.0
                    for step in steps
                ],
                device=device,
                dtype=torch.float32,
            ),
            "motion_duration_target_mask": torch.tensor(
                [
                    bool(step.get("motion_duration_target_mask", False))
                    if step is not None
                    else False
                    for step in steps
                ],
                device=device,
                dtype=torch.float32,
            ),
            "latest_instruction_input_ids": None,
            "latest_instruction_attention_mask": None,
            "latest_instruction_labels": None,
            "latest_instruction_recency_ids": None,
            "instruction_memory_input_ids": None,
            "instruction_memory_attention_mask": None,
            "instruction_memory_labels": None,
            "instruction_memory_recency_ids": None,
        }
        smoothness_context_presence = [
            "smoothness_context_actions" in step for step in steps if step is not None
        ]
        if any(smoothness_context_presence) and (not all(smoothness_context_presence)):
            raise ValueError("A stream batch cannot mix rows with and without temporal context")
        output["smoothness_context_actions"] = (
            stack_fixed("smoothness_context_actions", dtype=torch.float32)
            if smoothness_context_presence and all(smoothness_context_presence)
            else None
        )
        framewise_presence = ["action_control_labels" in step for step in steps if step is not None]
        if any(framewise_presence) and (not all(framewise_presence)):
            raise ValueError("A stream batch cannot mix scalar-only and framewise control targets")
        if framewise_presence and all(framewise_presence):
            output["action_control_labels"] = stack_fixed("action_control_labels", dtype=torch.long)
        else:
            horizon = int(output["actions"].shape[1])
            output["action_control_labels"] = torch.tensor(
                [int(step.get("control_label", 0)) if step is not None else 0 for step in steps],
                device=device,
                dtype=torch.long,
            )[:, None].expand(-1, horizon)
        semantic_update_required = any(
            (step is not None and bool(step.get("update_semantic_cache", True)) for step in steps)
        )
        if not semantic_update_required:
            output.update(
                {
                    "vlm_hidden_states": None,
                    "attention_mask": None,
                    "stream_input_ids": None,
                    "stream_input_features": None,
                    "stream_feature_attention_mask": None,
                }
            )
            return output
        semantic_template = next(
            (
                step
                for step in steps
                if step is not None and bool(step.get("update_semantic_cache", True))
            ),
            None,
        )
        if semantic_template is None:
            raise RuntimeError("Semantic update has no real template row")
        if "stream_input_ids" in semantic_template:
            required = (
                "stream_input_ids",
                "stream_attention_mask",
                "stream_input_features",
                "stream_feature_attention_mask",
            )
            missing = [
                key
                for step in steps
                if step is not None and bool(step.get("update_semantic_cache", True))
                for key in required
                if key not in step
            ]
            if missing:
                raise ValueError(
                    f"Incomplete Movens-Live Qwen stream tensors: {sorted(set(missing))}"
                )

            def stack_qwen_fixed(key: str, *, dtype: torch.dtype, inert_zero: bool) -> torch.Tensor:
                template_value = self._as_tensor(semantic_template[key])
                rows = []
                for step in steps:
                    if step is None or not bool(step.get("update_semantic_cache", True)):
                        value = (
                            torch.zeros_like(template_value)
                            if inert_zero
                            else template_value.clone()
                        )
                    else:
                        value = self._as_tensor(step[key])
                    if tuple(value.shape) != tuple(template_value.shape):
                        raise ValueError(
                            f"Qwen source rows at one stream position must have identical {key} shapes: expected={tuple(template_value.shape)} got={tuple(value.shape)}"
                        )
                    rows.append(value)
                return torch.stack(rows).to(device=device, dtype=dtype, non_blocking=True)

            template_ids = (
                self._as_tensor(semantic_template["stream_input_ids"])
                .to(dtype=torch.long)
                .reshape(-1)
            )
            id_rows: list[torch.Tensor] = []
            mask_rows: list[torch.Tensor] = []
            max_current_tokens = 0
            for step in steps:
                if step is None or not bool(step.get("update_semantic_cache", True)):
                    ids = template_ids.clone()
                    mask = torch.zeros_like(ids)
                else:
                    ids = self._as_tensor(step["stream_input_ids"]).to(dtype=torch.long).reshape(-1)
                    mask = (
                        self._as_tensor(step["stream_attention_mask"])
                        .to(dtype=torch.long)
                        .reshape(-1)
                    )
                    if ids.shape != mask.shape:
                        raise ValueError(
                            f"Qwen stream ids/mask differ before dynamic-slot padding: ids={tuple(ids.shape)} mask={tuple(mask.shape)}"
                        )
                id_rows.append(ids)
                mask_rows.append(mask)
                max_current_tokens = max(max_current_tokens, int(ids.numel()))
            input_ids = torch.zeros((len(steps), max_current_tokens), dtype=torch.long)
            input_mask = torch.zeros_like(input_ids)
            for row, (ids, mask) in enumerate(zip(id_rows, mask_rows)):
                count = int(ids.numel())
                input_ids[row, :count] = ids
                input_mask[row, :count] = mask
            output.update(
                {
                    "vlm_hidden_states": None,
                    "stream_input_ids": input_ids.to(device=device, non_blocking=True),
                    "attention_mask": input_mask.to(device=device, non_blocking=True),
                    "stream_input_features": stack_qwen_fixed(
                        "stream_input_features", dtype=torch.float32, inert_zero=True
                    ),
                    "stream_feature_attention_mask": stack_qwen_fixed(
                        "stream_feature_attention_mask", dtype=torch.long, inert_zero=False
                    ),
                }
            )
            latest_instruction = self._pack_latest_instruction_targets(steps)
            if latest_instruction is not None:
                (
                    output["latest_instruction_input_ids"],
                    output["latest_instruction_attention_mask"],
                    output["latest_instruction_labels"],
                    output["latest_instruction_recency_ids"],
                ) = latest_instruction
            instruction_memory = self._pack_instruction_memory_targets(steps)
            if instruction_memory is not None:
                (
                    output["instruction_memory_input_ids"],
                    output["instruction_memory_attention_mask"],
                    output["instruction_memory_labels"],
                    output["instruction_memory_recency_ids"],
                ) = instruction_memory
            return output
        template_hidden = self._as_tensor(semantic_template["vlm_hidden_states"])
        if template_hidden.ndim != 2:
            raise ValueError(
                f"vlm_hidden_states must have shape (tokens, dim) before batching, got {tuple(template_hidden.shape)}"
            )
        feature_dim = int(template_hidden.shape[-1])
        hidden_rows: list[torch.Tensor] = []
        attention_rows: list[torch.Tensor] = []
        max_tokens = 0
        for step in steps:
            if step is None or not bool(step.get("update_semantic_cache", True)):
                hidden = torch.empty((0, feature_dim), dtype=template_hidden.dtype)
                attention = torch.empty((0,), dtype=torch.long)
            else:
                hidden = self._as_tensor(step["vlm_hidden_states"])
                if hidden.ndim != 2 or int(hidden.shape[-1]) != feature_dim:
                    raise ValueError(
                        f"All hidden rows in a source batch must share feature dim: expected={feature_dim}, got={tuple(hidden.shape)}"
                    )
                raw_attention = step.get("attention_mask")
                attention = (
                    torch.ones(int(hidden.shape[0]), dtype=torch.long)
                    if raw_attention is None
                    else self._as_tensor(raw_attention).to(dtype=torch.long).reshape(-1)
                )
                if int(attention.numel()) != int(hidden.shape[0]):
                    raise ValueError(
                        f"Hidden/attention token lengths differ before batching: hidden={hidden.shape[0]} mask={attention.numel()}"
                    )
            hidden_rows.append(hidden)
            attention_rows.append(attention)
            max_tokens = max(max_tokens, int(hidden.shape[0]))
        hidden_batch = torch.zeros(
            (len(steps), max_tokens, feature_dim), dtype=template_hidden.dtype
        )
        attention_batch = torch.zeros((len(steps), max_tokens), dtype=torch.long)
        for row, (hidden, attention) in enumerate(zip(hidden_rows, attention_rows)):
            tokens = int(hidden.shape[0])
            if tokens:
                hidden_batch[row, :tokens] = hidden
                attention_batch[row, :tokens] = attention
        output.update(
            {
                "vlm_hidden_states": hidden_batch.to(device=device),
                "attention_mask": attention_batch.to(device=device),
                "stream_input_ids": None,
                "stream_input_features": None,
                "stream_feature_attention_mask": None,
            }
        )
        return output

    @staticmethod
    def _masked_action_loss_per_sample_by_dim(
        loss_action: torch.Tensor, action_mask: torch.Tensor, *, reference_frames: int
    ) -> torch.Tensor:
        if loss_action.ndim != 3 or int(reference_frames) <= 0:
            raise ValueError(
                f"Expected action loss (B,T,D) and positive reference frames, got loss={tuple(loss_action.shape)} frames={reference_frames}"
            )
        mask = action_mask.to(device=loss_action.device, dtype=loss_action.dtype)
        if mask.ndim == 2:
            mask = mask.unsqueeze(-1).expand_as(loss_action)
        elif mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask.expand_as(loss_action)
        if tuple(mask.shape) != tuple(loss_action.shape):
            raise ValueError(
                f"actions_mask must match action loss after expansion: mask={tuple(mask.shape)} loss={tuple(loss_action.shape)}"
            )
        valid_count = mask.sum(dim=1)
        per_sample_dim = (loss_action * mask).sum(dim=1) / valid_count.clamp_min(1.0)
        per_sample_dim = torch.where(
            valid_count > 0, per_sample_dim, torch.zeros_like(per_sample_dim)
        )
        return per_sample_dim * float(reference_frames)

    @staticmethod
    def _flow_velocity_to_clean_action(
        noisy_action: torch.Tensor, predicted_velocity: torch.Tensor, sigmas: torch.Tensor
    ) -> torch.Tensor:
        if noisy_action.shape != predicted_velocity.shape:
            raise ValueError(
                f"Flow tensors must have identical shapes: noisy={tuple(noisy_action.shape)} velocity={tuple(predicted_velocity.shape)}"
            )
        sigma = sigmas.to(device=noisy_action.device, dtype=torch.float32)
        if sigma.ndim == 1:
            sigma = sigma[:, None, None]
        if sigma.ndim != 3 or sigma.shape[0] != noisy_action.shape[0]:
            raise ValueError(
                f"Flow sigma must broadcast as (B,1,1), got {tuple(sigma.shape)} for {tuple(noisy_action.shape)}"
            )
        return noisy_action.float() - sigma * predicted_velocity.float()

    @staticmethod
    def _temporal_difference_loss_per_sample_by_dim(
        predicted_target: torch.Tensor,
        target: torch.Tensor,
        known_prefix: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        order: int,
    ) -> torch.Tensor:
        if order not in {1, 2}:
            raise ValueError(f"Temporal derivative order must be 1 or 2, got {order}")
        if predicted_target.shape != target.shape or predicted_target.ndim != 3:
            raise ValueError(
                f"Temporal targets must match as (B,T,D): prediction={tuple(predicted_target.shape)} target={tuple(target.shape)}"
            )
        if (
            known_prefix.ndim != 3
            or known_prefix.shape[0] != target.shape[0]
            or known_prefix.shape[2] != target.shape[2]
            or (known_prefix.shape[1] < order)
        ):
            raise ValueError(
                f"RTC prefix cannot support requested temporal derivative: prefix={tuple(known_prefix.shape)} order={order}"
            )
        mask = target_mask.to(device=target.device, dtype=torch.float32)
        if mask.ndim == 2:
            mask = mask.unsqueeze(-1).expand_as(target)
        elif mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask.expand_as(target)
        if tuple(mask.shape) != tuple(target.shape):
            raise ValueError(
                f"Temporal target mask must match (B,T,D): mask={tuple(mask.shape)} target={tuple(target.shape)}"
            )
        prediction = torch.cat([known_prefix.float(), predicted_target.float()], dim=1)
        reference = torch.cat([known_prefix.float(), target.float()], dim=1)
        active = (mask.sum(dim=(1, 2)) > 0).to(dtype=mask.dtype)
        prefix_mask = active[:, None, None].expand(-1, known_prefix.shape[1], target.shape[2])
        full_mask = torch.cat([prefix_mask, mask], dim=1)
        if order == 1:
            predicted_difference = prediction[:, 1:] - prediction[:, :-1]
            target_difference = reference[:, 1:] - reference[:, :-1]
            difference_mask = full_mask[:, 1:] * full_mask[:, :-1]
            first_index = known_prefix.shape[1] - 1
        else:
            predicted_difference = (
                prediction[:, 2:] - 2.0 * prediction[:, 1:-1] + prediction[:, :-2]
            )
            target_difference = reference[:, 2:] - 2.0 * reference[:, 1:-1] + reference[:, :-2]
            difference_mask = full_mask[:, 2:] * full_mask[:, 1:-1] * full_mask[:, :-2]
            first_index = known_prefix.shape[1] - 2
        error = (
            predicted_difference[:, first_index:] - target_difference[:, first_index:]
        ).square()
        derivative_mask = difference_mask[:, first_index:]
        if error.shape[1] != target.shape[1]:
            raise RuntimeError(
                f"RTC-aware temporal derivative length changed unexpectedly: error={tuple(error.shape)} target={tuple(target.shape)}"
            )
        valid_count = derivative_mask.sum(dim=1)
        per_sample_dim = (error * derivative_mask).sum(dim=1) / valid_count.clamp_min(1.0)
        per_sample_dim = torch.where(
            valid_count > 0, per_sample_dim, torch.zeros_like(per_sample_dim)
        )
        return per_sample_dim * float(target.shape[1])

    @classmethod
    def _clean_action_smoothness_losses(
        cls,
        predicted_target: torch.Tensor,
        target: torch.Tensor,
        known_prefix: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if target.shape[-1] not in (39, 40):
            raise ValueError(
                f"Temporal smoothness requires TextOp39 or Root40 actions, got D={target.shape[-1]}"
            )
        velocity = cls._temporal_difference_loss_per_sample_by_dim(
            predicted_target, target, known_prefix, target_mask, order=1
        )
        acceleration = cls._temporal_difference_loss_per_sample_by_dim(
            predicted_target, target, known_prefix, target_mask, order=2
        )
        return {
            "joint_velocity_loss": velocity[:, :29].mean(dim=-1),
            "joint_acceleration_loss": acceleration[:, :29].mean(dim=-1),
            "root_continuity_loss": velocity[:, 29 : target.shape[-1] - 2].mean(dim=-1),
        }

    @staticmethod
    def _full_temporal_difference_loss_per_sample_by_dim(
        predicted: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor, *, order: int
    ) -> torch.Tensor:
        if order not in {1, 2}:
            raise ValueError(f"Temporal derivative order must be 1 or 2, got {order}")
        if predicted.shape != target.shape or predicted.ndim != 3:
            raise ValueError(
                f"Full temporal tensors must match as (B,T,D): prediction={tuple(predicted.shape)} target={tuple(target.shape)}"
            )
        mask = valid_mask.to(device=target.device, dtype=torch.float32)
        if mask.ndim == 2:
            mask = mask.unsqueeze(-1).expand_as(target)
        elif mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask.expand_as(target)
        if tuple(mask.shape) != tuple(target.shape):
            raise ValueError(
                f"Full temporal mask must match (B,T,D): mask={tuple(mask.shape)} target={tuple(target.shape)}"
            )
        if order == 1:
            predicted_difference = predicted.float()[:, 1:] - predicted.float()[:, :-1]
            target_difference = target.float()[:, 1:] - target.float()[:, :-1]
            difference_mask = mask[:, 1:] * mask[:, :-1]
        else:
            predicted_difference = (
                predicted.float()[:, 2:]
                - 2.0 * predicted.float()[:, 1:-1]
                + predicted.float()[:, :-2]
            )
            target_difference = (
                target.float()[:, 2:] - 2.0 * target.float()[:, 1:-1] + target.float()[:, :-2]
            )
            difference_mask = mask[:, 2:] * mask[:, 1:-1] * mask[:, :-2]
        error = (predicted_difference - target_difference).square()
        valid_count = difference_mask.sum(dim=1)
        per_sample_dim = (error * difference_mask).sum(dim=1) / valid_count.clamp_min(1.0)
        per_sample_dim = torch.where(
            valid_count > 0, per_sample_dim, torch.zeros_like(per_sample_dim)
        )
        return per_sample_dim * float(target.shape[1])

    @classmethod
    def _clean_action_smoothness_losses_full(
        cls, predicted: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if target.shape[-1] not in (39, 40):
            raise ValueError(
                f"Temporal smoothness requires TextOp39 or Root40 actions, got D={target.shape[-1]}"
            )
        velocity = cls._full_temporal_difference_loss_per_sample_by_dim(
            predicted, target, valid_mask, order=1
        )
        acceleration = cls._full_temporal_difference_loss_per_sample_by_dim(
            predicted, target, valid_mask, order=2
        )
        return {
            "joint_velocity_loss": velocity[:, :29].mean(dim=-1),
            "joint_acceleration_loss": acceleration[:, :29].mean(dim=-1),
            "root_continuity_loss": velocity[:, 29 : target.shape[-1] - 2].mean(dim=-1),
        }

    @classmethod
    def _clean_action_smoothness_losses_across_window(
        cls,
        predicted: torch.Tensor,
        target: torch.Tensor,
        observed_context: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if observed_context.ndim != 3 or observed_context.shape[1:] != (2, target.shape[-1]):
            raise ValueError(
                f"Cross-window temporal context must have shape (B,2,D): context={tuple(observed_context.shape)} target={tuple(target.shape)}"
            )
        if observed_context.shape[0] != target.shape[0]:
            raise ValueError(
                f"Cross-window temporal context batch differs from target: context={tuple(observed_context.shape)} target={tuple(target.shape)}"
            )
        return cls._clean_action_smoothness_losses(predicted, target, observed_context, valid_mask)

    @staticmethod
    def _duration_distribution_loss(
        logits: torch.Tensor,
        target_log1p_seconds: torch.Tensor,
        *,
        minimum_seconds: float,
        maximum_seconds: float,
    ) -> torch.Tensor:
        if logits.ndim != 2 or logits.shape[1] < 4:
            raise ValueError(
                f"Duration-distribution logits must have shape (B,bins>=4), got {tuple(logits.shape)}"
            )
        if target_log1p_seconds.shape != logits.shape[:1]:
            raise ValueError(
                f"Duration target must contain one value per row: logits={tuple(logits.shape)} target={tuple(target_log1p_seconds.shape)}"
            )
        minimum = math.log1p(float(minimum_seconds))
        maximum = math.log1p(float(maximum_seconds))
        if not 0.0 < minimum < maximum:
            raise ValueError("Duration distribution requires 0 < min < max")
        position = (
            (target_log1p_seconds.clamp(minimum, maximum) - minimum)
            / (maximum - minimum)
            * float(logits.shape[1] - 1)
        )
        lower = position.floor().to(torch.long)
        upper = (lower + 1).clamp_max(logits.shape[1] - 1)
        upper_weight = position - lower.to(position.dtype)
        negative_log_probability = -F.log_softmax(logits.float(), dim=-1)
        return (
            negative_log_probability.gather(-1, lower[:, None])[:, 0] * (1.0 - upper_weight)
            + negative_log_probability.gather(-1, upper[:, None])[:, 0] * upper_weight
        )

    def _forward_stream_batch(
        self,
        model,
        source_ids: list[str],
        steps: list[dict[str, Any] | None],
        cache: SemanticKVCache,
        sampler: DistributedFlowRandomSampler,
        reused_condition: dict[str, torch.Tensor] | None = None,
        packed_batch: dict[str, torch.Tensor | None] | None = None,
        random_batch=None,
    ) -> tuple[dict[str, torch.Tensor], SemanticKVCache]:
        if len(source_ids) != len(steps):
            raise ValueError(
                f"source/step batch mismatch: sources={len(source_ids)} steps={len(steps)}"
            )
        for source_id, step in zip(source_ids, steps):
            if step is not None and str(step["source_id"]) != source_id:
                raise RuntimeError(
                    f"Refusing to mix stream rows across source caches: cache_source={source_id} step_source={step['source_id']}"
                )
        packed = self._pack_stream_batch(steps) if packed_batch is None else packed_batch
        active_train_cfg = getattr(getattr(self, "cfg", None), "train", None)
        semantics_version = int(24)
        actions = packed["actions"]
        action_mask = packed["actions_mask"]
        if actions is None or action_mask is None:
            raise RuntimeError("Packed action tensors are missing")
        action_horizon = int(getattr(self, "ac_chunk", actions.shape[1]))
        if int(actions.shape[1]) != action_horizon:
            raise RuntimeError(
                f"Full-duplex RTC requires the complete action horizon in each stream row: got {tuple(actions.shape)} horizon={action_horizon}"
            )
        random_batch = sampler.sample_like(actions) if random_batch is None else random_batch
        labels = torch.tensor(
            [int(step["control_label"]) if step is not None else 0 for step in steps],
            device=self.device,
            dtype=torch.long,
        )
        frame_control_labels = packed["action_control_labels"]
        expected_frame_label_shape = tuple(action_mask.shape[:2])
        if (
            frame_control_labels is None
            or tuple(frame_control_labels.shape) != expected_frame_label_shape
        ):
            raise RuntimeError(
                f"Framewise control labels must match the 30-frame action mask: labels={(None if frame_control_labels is None else tuple(frame_control_labels.shape))} mask_frames={expected_frame_label_shape}"
            )
        if 24 in {12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24}:
            missing_frame_labels = [
                index
                for (index, step) in enumerate(steps)
                if step is not None and "action_control_labels" not in step
            ]
            if missing_frame_labels:
                raise RuntimeError(
                    f"Semantics v12 requires explicit per-frame control labels; missing_rows={missing_frame_labels}"
                )
            phase_consistent_mask = frame_control_labels.eq(labels[:, None])
        else:
            phase_consistent_mask = torch.ones(
                action_mask.shape[:2], device=action_mask.device, dtype=torch.bool
            )
        action_supervision_mask = (
            torch.ones_like(phase_consistent_mask)
            if 24 in {19, 20, 21, 22, 23, 24}
            else phase_consistent_mask
        )
        delays = getattr(random_batch, "delay", None)
        if delays is None:
            delays = torch.full(
                (actions.shape[0],),
                int(self.rtc_train_overlap),
                device=actions.device,
                dtype=torch.long,
            )
        delays = delays.to(device=actions.device, dtype=torch.long).reshape(-1)
        model_cfg = getattr(self, "model_cfg", None)
        max_delay = int(getattr(model_cfg, "max_delay", self.rtc_train_overlap + 1))
        if delays.shape[0] != actions.shape[0] or bool(
            ((delays < 0) | (delays >= max_delay)).any().item()
        ):
            raise RuntimeError(
                f"RTC delays must satisfy 0 <= delay < {max_delay}, got={delays.tolist()}"
            )
        source_start = torch.tensor(
            [bool(step is not None and int(step.get("step_index", -1)) == 0) for step in steps],
            device=actions.device,
            dtype=torch.bool,
        )
        real_source_row = torch.tensor(
            [step is not None for step in steps], device=actions.device, dtype=torch.bool
        )
        delays = torch.where(source_start, torch.zeros_like(delays), delays)
        control_transition = torch.tensor(
            [bool(step is not None and step.get("control_transition", False)) for step in steps],
            device=actions.device,
            dtype=torch.bool,
        )
        if 24 in {12, 13, 14, 15, 16, 17, 18}:
            delays = torch.where(control_transition, torch.zeros_like(delays), delays)
        elif 24 in {19, 20, 21, 22, 23, 24}:
            delays = torch.where(
                control_transition & ~source_start,
                torch.full_like(delays, int(self.rtc_train_overlap)),
                delays,
            )
        frame_ids = torch.arange(actions.shape[1], device=actions.device, dtype=torch.long)[None, :]
        prefix_mask = frame_ids < delays[:, None]
        sigmas = random_batch.sigmas.to(device=actions.device, dtype=torch.float32).reshape(-1)
        sigma_by_frame = torch.where(
            prefix_mask, torch.zeros_like(sigmas[:, None]), sigmas[:, None]
        )
        sigma_action = sigma_by_frame[:, :, None]
        noisy_actions = (1.0 - sigma_action) * actions + sigma_action * random_batch.noise
        target_velocity = random_batch.noise - actions
        timesteps = sigma_by_frame * float(self.train_diffusion_steps)
        target_mask = (
            action_mask
            * (~prefix_mask).to(action_mask.dtype)[:, :, None]
            * action_supervision_mask.to(action_mask.dtype)[:, :, None]
        )
        future_progress = packed["future_progress"]
        if future_progress is None or tuple(future_progress.shape[:2]) != tuple(
            action_mask.shape[:2]
        ):
            raise RuntimeError(
                f"Future-progress rows must match the complete action horizon: progress={(None if future_progress is None else tuple(future_progress.shape))} mask_frames={tuple(action_mask.shape[:2])}"
            )
        if 24 in {19, 20, 21, 22, 23, 24}:
            motion_tail = labels[:, None].eq(MOTION_TOKEN_ID) & ~frame_control_labels.eq(
                MOTION_TOKEN_ID
            )
            completed_motion_progress = future_progress.new_tensor([1.0, 0.0, 1.0, 0.0, 1.0]).view(
                1, 1, 5
            )
            future_progress = torch.where(
                motion_tail[:, :, None], completed_motion_progress, future_progress
            )
        update_mask = [
            bool(step["update_semantic_cache"]) if step is not None else False for step in steps
        ]
        if any(update_mask) and reused_condition is not None:
            raise RuntimeError("A new Qwen window must replace, not reuse, the old condition")
        if not any(update_mask) and reused_condition is None:
            raise RuntimeError("Dense action-only steps require the preceding Qwen condition")
        reused_kwargs = {}
        if reused_condition is not None:
            reused_kwargs = {
                "reused_condition_hidden_states": reused_condition["condition_hidden_states"],
                "reused_condition_attention_mask": reused_condition["condition_attention_mask"],
                "reused_control_logits": reused_condition["control_logits"],
                "reused_control_probabilities": reused_condition["control_probabilities"],
                "reused_control_condition_weights": reused_condition["control_condition_weights"],
                "reused_control_entropy": reused_condition["control_entropy"],
                "reused_memory_token": reused_condition["memory_token"],
            }
            if "motion_duration_log1p_seconds" in reused_condition:
                reused_kwargs["reused_motion_duration_log1p_seconds"] = reused_condition[
                    "motion_duration_log1p_seconds"
                ]
            if "motion_duration_logits" in reused_condition:
                reused_kwargs["reused_motion_duration_logits"] = reused_condition[
                    "motion_duration_logits"
                ]
        output = model(
            source_ids=source_ids,
            kv_cache=cache,
            update_semantic_cache=update_mask,
            vlm_hidden_states=packed["vlm_hidden_states"],
            attention_mask=packed["attention_mask"],
            action_samples=noisy_actions,
            known_action_prefix=None,
            states=packed["states"],
            timestep=timesteps,
            progress=packed["progress"],
            future_progress=future_progress,
            control_progress=packed["control_progress"],
            previous_control_ids=packed["previous_control_ids"],
            control_rtc_prefix=actions[:, : self.rtc_train_overlap],
            control_rtc_mask=(~source_start & real_source_row)[:, None].expand(
                -1, self.rtc_train_overlap
            ),
            stream_input_ids=packed["stream_input_ids"],
            stream_input_features=packed["stream_input_features"],
            stream_feature_attention_mask=packed["stream_feature_attention_mask"],
            latest_instruction_input_ids=packed["latest_instruction_input_ids"],
            latest_instruction_attention_mask=packed["latest_instruction_attention_mask"],
            latest_instruction_labels=packed["latest_instruction_labels"],
            latest_instruction_recency_ids=packed["latest_instruction_recency_ids"],
            instruction_memory_input_ids=packed["instruction_memory_input_ids"],
            instruction_memory_attention_mask=packed["instruction_memory_attention_mask"],
            instruction_memory_labels=packed["instruction_memory_labels"],
            instruction_memory_recency_ids=packed["instruction_memory_recency_ids"],
            action_active_mask=torch.tensor(
                [step is not None for step in steps], device=self.device, dtype=torch.bool
            )
            if bool(getattr(active_train_cfg, "compact_inactive_action_rows", True))
            else None,
            **reused_kwargs,
        )
        if output.action.shape != target_velocity.shape:
            raise RuntimeError(
                f"Streaming action shape mismatch: pred={tuple(output.action.shape)} target={tuple(target_velocity.shape)}"
            )
        element_loss = F.mse_loss(output.action.float(), target_velocity.float(), reduction="none")
        loss_by_sample_dim = self._masked_action_loss_per_sample_by_dim(
            element_loss, target_mask, reference_frames=int(target_velocity.shape[1])
        )
        action_loss = (
            loss_by_sample_dim * self.loss_w.unsqueeze(0) * self.loss_group_w.unsqueeze(0)
        ).sum(dim=-1)
        smoothness_weights = (
            float(getattr(active_train_cfg, "joint_velocity_loss_weight", 0.0)),
            float(getattr(active_train_cfg, "joint_acceleration_loss_weight", 0.0)),
            float(getattr(active_train_cfg, "root_continuity_loss_weight", 0.0)),
        )
        stationary_root_height_weight = float(
            getattr(active_train_cfg, "stationary_root_height_loss_weight", 0.0)
        )
        if (
            any((weight > 0.0 for weight in smoothness_weights))
            or stationary_root_height_weight > 0.0
        ):
            predicted_clean_action = self._flow_velocity_to_clean_action(
                noisy_actions, output.action, sigma_by_frame[:, :, None]
            )
            smooth_prediction = torch.where(
                prefix_mask[:, :, None], actions.float(), predicted_clean_action
            )
            smoothness_mask = (
                action_mask * action_supervision_mask.to(action_mask.dtype)[:, :, None]
            )
            if 24 >= 15:
                observed_context = packed.get("smoothness_context_actions")
                if observed_context is None:
                    raise RuntimeError(
                        "Semantics v15 requires two source-local action tokens before every dense target"
                    )
                smoothness_losses = self._clean_action_smoothness_losses_across_window(
                    smooth_prediction, actions.float(), observed_context, smoothness_mask
                )
            else:
                smoothness_losses = self._clean_action_smoothness_losses_full(
                    smooth_prediction, actions.float(), smoothness_mask
                )
        else:
            zero_loss = torch.zeros_like(action_loss)
            smoothness_losses = {
                "joint_velocity_loss": zero_loss,
                "joint_acceleration_loss": zero_loss,
                "root_continuity_loss": zero_loss,
            }
            predicted_clean_action = None
        if stationary_root_height_weight > 0.0:
            if predicted_clean_action is None:
                raise RuntimeError("Stationary root-height loss has no clean prediction")
            stationary_mask = (
                frame_control_labels.ne(MOTION_TOKEN_ID)
                & action_supervision_mask
                & ~prefix_mask
                & action_mask.bool().any(dim=-1)
            ).to(dtype=torch.float32)
            height_error = (
                predicted_clean_action[..., actions.shape[-1] - 3].float()
                - actions[..., actions.shape[-1] - 3].float()
            ).square()
            stationary_count = stationary_mask.sum(dim=1)
            stationary_root_height_loss = (
                (height_error * stationary_mask).sum(dim=1)
                / stationary_count.clamp_min(1.0)
                * float(actions.shape[1])
            )
            stationary_root_height_loss = torch.where(
                stationary_count > 0,
                stationary_root_height_loss,
                torch.zeros_like(stationary_root_height_loss),
            )
        else:
            stationary_root_height_loss = torch.zeros_like(action_loss)
        if output.control_logits is None:
            raise RuntimeError("Full-duplex model returned no control logits")
        if output.control_probabilities is None or output.control_entropy is None:
            raise RuntimeError("Fused model returned no serial-control diagnostics")
        semantic_update_mask = torch.tensor(update_mask, device=self.device, dtype=torch.float32)
        control_loss = (
            F.cross_entropy(output.control_logits.float(), labels, reduction="none")
            * semantic_update_mask
        )
        control_no_motion_loss = (
            _control_no_motion_loss(output.control_logits) * semantic_update_mask
        )
        control_correct = (output.control_logits.argmax(dim=-1) == labels).float()
        if (
            getattr(getattr(self, "model_cfg", None), "interaction_architecture", "legacy")
            == "cross_writeback"
        ):
            from movens_live.models.interaction.control_metrics import record_control

            record_control(self, output, labels, update_mask, source_ids)
        duration_semantic_mask = (
            torch.ones_like(semantic_update_mask)
            if int(getattr(getattr(self, "train_cfg", None), "stage", 0)) == 2
            and reused_condition is not None
            else semantic_update_mask
        )
        duration_target_mask = (
            packed["motion_duration_target_mask"].float() * duration_semantic_mask
        )
        duration_target_seconds = packed["motion_duration_target_seconds"].float()
        duration_enabled = 24 in {16, 17, 18, 19, 20, 21, 22, 23, 24}
        if duration_enabled:
            if output.motion_duration_log1p_seconds is None:
                raise RuntimeError("Semantics v16-24 model returned no motion-duration prediction")
            duration_prediction = output.motion_duration_log1p_seconds.float()
            duration_target_log = torch.log1p(duration_target_seconds.clamp_min(0.0))
            if 24 in {22, 23, 24}:
                if output.motion_duration_logits is None:
                    raise RuntimeError("Semantics v22-v24 model returned no duration distribution")
                duration_loss = (
                    self._duration_distribution_loss(
                        output.motion_duration_logits,
                        duration_target_log,
                        minimum_seconds=float(self.model_cfg.motion_duration_min_seconds),
                        maximum_seconds=float(self.model_cfg.motion_duration_max_seconds),
                    )
                    * duration_target_mask
                )
            else:
                duration_loss = (
                    F.smooth_l1_loss(duration_prediction, duration_target_log, reduction="none")
                    * duration_target_mask
                )
            duration_seconds = torch.expm1(
                duration_prediction.clamp(min=0.0, max=math.log1p(3600.0))
            )
            duration_mae_seconds = (
                duration_seconds - duration_target_seconds
            ).abs() * duration_target_mask
        else:
            duration_loss = torch.zeros_like(action_loss)
            duration_mae_seconds = torch.zeros_like(action_loss)
        instruction_enabled = 24 in {18, 19, 20, 21, 22, 23, 24}
        has_instruction_targets = packed["latest_instruction_labels"] is not None
        if has_instruction_targets:
            if not instruction_enabled:
                raise RuntimeError("Latest-instruction targets are only valid in semantics v18-24")
            if (
                output.latest_instruction_loss is None
                or output.latest_instruction_token_correct is None
                or output.latest_instruction_token_count is None
            ):
                raise RuntimeError("Semantics v18-24 model dropped latest-instruction text loss")
            latest_instruction_loss = output.latest_instruction_loss.float()
            latest_instruction_token_correct = output.latest_instruction_token_correct.float()
            latest_instruction_token_count = output.latest_instruction_token_count.float()
            latest_instruction_target_mask = (latest_instruction_token_count > 0).float()
        else:
            latest_instruction_loss = torch.zeros_like(action_loss)
            latest_instruction_token_correct = torch.zeros_like(action_loss)
            latest_instruction_token_count = torch.zeros_like(action_loss)
            latest_instruction_target_mask = torch.zeros_like(action_loss)
        has_memory_targets = packed["instruction_memory_labels"] is not None
        if has_memory_targets:
            if not instruction_enabled:
                raise RuntimeError(
                    "Historical-instruction targets are only valid in semantics v18-24"
                )
            if (
                output.instruction_memory_loss is None
                or output.instruction_memory_token_correct is None
                or output.instruction_memory_token_count is None
            ):
                raise RuntimeError("Recency-aware model dropped historical-instruction text loss")
            instruction_memory_loss = output.instruction_memory_loss.float()
            instruction_memory_token_correct = output.instruction_memory_token_correct.float()
            instruction_memory_token_count = output.instruction_memory_token_count.float()
            instruction_memory_target_mask = (instruction_memory_token_count > 0).float()
        else:
            instruction_memory_loss = torch.zeros_like(action_loss)
            instruction_memory_token_correct = torch.zeros_like(action_loss)
            instruction_memory_token_count = torch.zeros_like(action_loss)
            instruction_memory_target_mask = torch.zeros_like(action_loss)
        if output.kv_cache is None:
            raise RuntimeError("Full-duplex model returned no KV cache")
        condition_owner = (
            self.accelerator.unwrap_model(model) if hasattr(self, "accelerator") else model
        )
        condition_fields = getattr(condition_owner, "_latest_reusable_condition", None)
        if not isinstance(condition_fields, dict):
            raise RuntimeError("Model did not retain its reusable condition")
        missing_condition = [key for (key, value) in condition_fields.items() if value is None]
        if missing_condition:
            raise RuntimeError(
                f"Full-duplex model returned an incomplete reusable condition: {missing_condition}"
            )
        self._last_forward_condition = condition_fields
        if int(getattr(getattr(self, "train_cfg", None), "stage", 0)) == 1:
            action_loss = action_loss * 0.0
            smoothness_losses = {key: value * 0.0 for (key, value) in smoothness_losses.items()}
            stationary_root_height_loss = stationary_root_height_loss * 0.0
            duration_loss = duration_loss * 0.0
            duration_mae_seconds = duration_mae_seconds * 0.0
            duration_target_mask = duration_target_mask * 0.0
        return (
            {
                "action_loss": action_loss,
                **smoothness_losses,
                "control_loss": control_loss,
                "control_no_motion_loss": control_no_motion_loss,
                "control_correct": control_correct,
                "control_labels": labels,
                "control_probabilities": output.control_probabilities,
                "control_entropy": output.control_entropy,
                "semantic_update_mask": semantic_update_mask,
                "stationary_root_height_loss": stationary_root_height_loss,
                "cross_phase_frames": (action_mask.bool().any(dim=-1) & ~phase_consistent_mask)
                .sum(dim=1)
                .to(dtype=torch.float32),
                "supervised_phase_frames": (
                    action_mask.bool().any(dim=-1) & action_supervision_mask
                )
                .sum(dim=1)
                .to(dtype=torch.float32),
                "control_transition": control_transition.to(dtype=torch.float32),
                "motion_duration_loss": duration_loss,
                "motion_duration_mae_seconds": duration_mae_seconds,
                "motion_duration_target_mask": duration_target_mask,
                "latest_instruction_loss": latest_instruction_loss,
                "latest_instruction_token_correct": latest_instruction_token_correct,
                "latest_instruction_token_count": latest_instruction_token_count,
                "latest_instruction_target_mask": latest_instruction_target_mask,
                "instruction_memory_loss": instruction_memory_loss,
                "instruction_memory_token_correct": instruction_memory_token_correct,
                "instruction_memory_token_count": instruction_memory_token_count,
                "instruction_memory_target_mask": instruction_memory_target_mask,
                "control_token_anchor_loss": getattr(output, "control_token_anchor_loss", None),
                **speech_auxiliary_losses(
                    output,
                    action_loss,
                    required=bool(
                        getattr(getattr(self, "model_cfg", None), "speech_visual_qa_enabled", False)
                    ),
                ),
            },
            output.kv_cache,
        )

    @staticmethod
    def _detach_reused_condition(
        condition: dict[str, torch.Tensor | None],
    ) -> dict[str, torch.Tensor]:
        detached: dict[str, torch.Tensor] = {}
        for key, value in condition.items():
            if value is None:
                raise RuntimeError(f"Cannot detach missing condition field {key}")
            detached[key] = value.detach()
        return detached

    def _forward_stream_step(
        self,
        model,
        step: dict[str, Any],
        cache: SemanticKVCache,
        sampler: DistributedFlowRandomSampler,
        reused_condition: dict[str, torch.Tensor] | None = None,
    ) -> tuple[dict[str, torch.Tensor], SemanticKVCache]:
        source_id = str(step["source_id"])
        (losses, next_cache) = self._forward_stream_batch(
            model, [source_id], [step], cache, sampler, reused_condition=reused_condition
        )
        return ({key: value[0] for (key, value) in losses.items()}, next_cache)

    def _begin_source_cache(self, source_ids: str | list[str]) -> SemanticKVCache:
        model = self.accelerator.unwrap_model(self.model)
        if not isinstance(model, MotionBranch):
            raise TypeError(f"Expected MotionBranch, got {type(model).__name__}")
        ids = [source_ids] if isinstance(source_ids, str) else list(source_ids)
        histories = getattr(self, "_relative_instruction_histories", {})
        for source_id in ids:
            histories.pop(str(source_id), None)
        return model.begin_source(ids)

    def _advance_padded_flow_rng(self, model: MotionBranch, *, source_batch_size: int) -> None:
        if self.flow_random_sampler is None:
            raise RuntimeError("Flow sampler is not ready")
        action_horizon = getattr(model, "action_horizon", None)
        if action_horizon is None:
            action_horizon = getattr(model, "action_chunk_size", None)
        if action_horizon is None:
            action_horizon = getattr(self, "ac_chunk", ACTION_CHUNK_FRAMES)
        self.flow_random_sampler.sample_like(
            torch.empty(
                (int(source_batch_size), int(action_horizon), int(model.action_dim)),
                device=self.device,
                dtype=torch.float32,
            )
        )

    def _global_max_stream_steps(self, local_steps: int) -> int:
        value = torch.tensor(int(local_steps), device=self.device, dtype=torch.long)
        if int(self.accelerator.num_processes) > 1:
            if not dist.is_initialized():
                raise RuntimeError("Full-duplex source alignment requires torch.distributed")
            dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return int(value.item())

    @staticmethod
    def _expected_cache_lengths(
        step_lists: list[list[dict[str, Any]]], *, max_cache_tokens: int
    ) -> tuple[int, ...]:
        output = []
        for steps in step_lists:
            updates = sum((bool(step["update_semantic_cache"]) for step in steps))
            output.append(min(updates, max_cache_tokens) if max_cache_tokens > 0 else updates)
        return tuple(output)

    @staticmethod
    def _control_log_metrics(metric_row: torch.Tensor) -> dict[str, float]:
        if metric_row.ndim != 1 or metric_row.numel() < 19:
            raise ValueError(
                f"Control metric row must be a flat tensor with at least 19 entries, got shape={tuple(metric_row.shape)}"
            )
        active_count = metric_row[17].clamp_min(1.0)
        control_count = metric_row[18]
        control_count_value = float(control_count.item())
        metrics = {
            "control_update_fraction": float((control_count / active_count).item()),
            "control_update_samples": control_count_value,
        }
        if control_count_value <= 0.0:
            return metrics
        metrics.update(
            {
                "loss_control": float((metric_row[1] / control_count).item()),
                "control_accuracy": float((metric_row[6] / control_count).item()),
                "control_entropy": float((metric_row[7] / control_count).item()),
                "control_probability_listen": float((metric_row[8] / control_count).item()),
                "control_probability_motion": float((metric_row[9] / control_count).item()),
                "control_probability_idle": float((metric_row[10] / control_count).item()),
            }
        )
        for name, correct_index, count_index in (
            ("control_accuracy_listen", 11, 14),
            ("control_accuracy_motion", 12, 15),
            ("control_accuracy_idle", 13, 16),
        ):
            phase_count = metric_row[count_index]
            phase_count_value = float(phase_count.item())
            if phase_count_value > 0.0:
                metrics[name] = float((metric_row[correct_index] / phase_count).item())
        return metrics

    def iter_optimizer_steps(
        self,
        batch: dict[str, Any],
        *,
        global_step_start: int,
        local_step: int,
        max_optimizer_events: int | None = None,
    ):
        if int(getattr(self.train_cfg, "stage", 0)) in {1, 2}:
            from movens_live.training.staged_full_duplex import iter_staged_steps

            yield from iter_staged_steps(
                self,
                batch,
                global_step_start=global_step_start,
                local_step=local_step,
                max_optimizer_events=max_optimizer_events,
            )
            return
        if self.flow_random_sampler is None:
            raise RuntimeError("Flow sampler is not ready; call prepare() before training")
        if int(self.train_cfg.gradient_accumulation_steps) != 1:
            raise ValueError(
                "Window-step full-duplex training requires gradient_accumulation_steps=1"
            )
        if bool(getattr(self.train_cfg, "skip_resumed_steps", False)):
            raise ValueError(
                "skip_resumed_steps cannot reconstruct an in-source KV cache. Resume full-duplex training only from a source-boundary checkpoint."
            )
        if int(getattr(self.train_cfg, "tbptt_unroll_steps", 0)) != 0:
            raise ValueError(
                "Movens-Live reserves tbptt_unroll_steps=0; use qwen_kv_gradient_horizon_windows for cache-graph truncation"
            )
        if max_optimizer_events is not None and int(max_optimizer_events) <= 0:
            return
        sources = list(batch.get("sources", []))
        if not sources:
            raise ValueError("A full-duplex batch must contain at least one complete source")
        cursor = getattr(self, "_source_cursor", None)
        if cursor is not None:
            cursor.validate_batch([source["source_id"] for source in sources], global_step_start)
        control_weight = float(getattr(self.train_cfg, "control_loss_weight", 1.0))
        joint_velocity_weight = float(getattr(self.train_cfg, "joint_velocity_loss_weight", 0.0))
        joint_acceleration_weight = float(
            getattr(self.train_cfg, "joint_acceleration_loss_weight", 0.0)
        )
        root_continuity_weight = float(getattr(self.train_cfg, "root_continuity_loss_weight", 0.0))
        stationary_root_height_weight = float(
            getattr(self.train_cfg, "stationary_root_height_loss_weight", 0.0)
        )
        motion_duration_weight = float(getattr(self.train_cfg, "motion_duration_loss_weight", 0.0))
        latest_instruction_weight = float(
            getattr(self.train_cfg, "latest_instruction_loss_weight", 0.0)
        )
        instruction_memory_weight = float(
            getattr(self.train_cfg, "instruction_memory_loss_weight", 0.0)
        )
        stop_enter_weight = float(getattr(self.train_cfg, "stop_enter_loss_weight", 0.0))
        stop_stay_weight = float(getattr(self.train_cfg, "stop_stay_loss_weight", 0.0))
        stop_release_weight = float(getattr(self.train_cfg, "stop_release_loss_weight", 0.0))
        balanced_stop_objective = stop_release_weight > 0.0
        stop_objective_enabled = (
            stop_enter_weight > 0.0 or stop_stay_weight > 0.0 or stop_release_weight > 0.0
        )
        source_pool_size = len(sources)
        configured_source_batch_size = int(
            getattr(self.train_cfg, "train_batch_size", source_pool_size)
        )
        source_slot_capacity = int(batch.get("source_slot_capacity", configured_source_batch_size))
        dynamic_source_refill = bool(batch.get("dynamic_source_refill", False)) and bool(
            getattr(self.train_cfg, "dynamic_source_refill", True)
        )
        if source_slot_capacity != configured_source_batch_size:
            raise RuntimeError(
                f"Window-step training received a different slot capacity: actual={source_slot_capacity} configured={configured_source_batch_size}"
            )
        if source_pool_size < source_slot_capacity or (
            not dynamic_source_refill and source_pool_size != source_slot_capacity
        ):
            raise RuntimeError(
                f"Dynamic source pool must fill every local slot, while the fixed policy accepts exactly one batch: pool={source_pool_size} slots={source_slot_capacity} dynamic={int(dynamic_source_refill)}"
            )
        global_source_capacity = source_slot_capacity * int(self.accelerator.num_processes)
        source_pool_scale = float(source_pool_size) / float(source_slot_capacity)
        if int(self.train_cfg.source_accumulation_groups) != 1:
            raise ValueError("Window-step training requires source_accumulation_groups=1")
        distributed = int(self.accelerator.num_processes) > 1
        if distributed and self.train_cfg.data_parallel != "ddp":
            raise ValueError("Window-step streaming currently requires DDP")
        dense_window_accumulation = int(
            getattr(self.train_cfg, "dense_window_accumulation_steps", 1)
        )
        if dense_window_accumulation < 1:
            raise ValueError("Dense-window accumulation must be positive")
        pool_source_ids: list[str] = []
        step_lists: list[list[dict[str, Any]]] = []
        for source in sources:
            source_id = str(source["source_id"])
            steps = list(source["steps"])
            if (
                getattr(getattr(self, "model_cfg", None), "instruction_memory_mode", "legacy")
                == "relative_window"
            ):
                from movens_live.training.staged_full_duplex import semantic_steps_with_audio_bounds

                steps = semantic_steps_with_audio_bounds(source, semantic_only=False)
            idle_count = int(source.get("action_idle_steps", source.get("idle_steps", 0)))
            listen_count = int(source.get("action_listen_steps", source["listen_steps"]))
            motion_count = int(source.get("action_motion_steps", source["motion_steps"]))
            if (
                idle_count < 0
                or listen_count <= 0
                or motion_count <= 0
                or (len(steps) != idle_count + listen_count + motion_count)
            ):
                raise RuntimeError(
                    f"Invalid source sequence {source_id}: idle={idle_count}, listen={listen_count}, motion={motion_count}, total={len(steps)}"
                )
            actual_phase_counts = {"idle": 0, "listen": 0, "motion": 0}
            for offset, step in enumerate(steps):
                phase = str(step["phase"])
                if phase not in actual_phase_counts:
                    raise RuntimeError(
                        f"Unsupported source phase for {source_id} at {offset}: {phase!r}"
                    )
                actual_phase_counts[phase] += 1
                action_substep_value = step.get("action_substep")
                should_update = (
                    bool(step["update_semantic_cache"])
                    if action_substep_value is None
                    else int(action_substep_value) == 0
                )
                if bool(step["update_semantic_cache"]) != should_update:
                    raise RuntimeError(
                        f"Qwen must update only at the first dense action sample: source={source_id} offset={offset} phase={phase} substep={action_substep_value}"
                    )
            declared_phase_counts = {
                "idle": idle_count,
                "listen": listen_count,
                "motion": motion_count,
            }
            if actual_phase_counts != declared_phase_counts:
                raise RuntimeError(
                    f"Source phase counts disagree for {source_id}: steps={actual_phase_counts} declared={declared_phase_counts}"
                )
            pool_source_ids.append(source_id)
            step_lists.append(steps)
        stop_enter_dense_weights: list[dict[int, float]] = []
        stop_stay_dense_weights: list[dict[int, float]] = []
        stop_release_dense_weights: list[dict[int, float]] = []
        local_stop_event_count = 0
        local_stop_release_event_count = 0
        for source, steps in zip(sources, step_lists):
            dense_enter: dict[int, float] = {}
            dense_stay: dict[int, float] = {}
            dense_release: dict[int, float] = {}
            if stop_objective_enabled:
                semantic_offsets = [
                    offset
                    for (offset, step) in enumerate(steps)
                    if bool(step["update_semantic_cache"])
                ]
                semantic_steps = [steps[offset] for offset in semantic_offsets]
                (enter, stay, event_count) = _stop_control_supervision_weights(
                    source, semantic_steps
                )
                for semantic_index, dense_offset in enumerate(semantic_offsets):
                    if enter[semantic_index] != 0.0:
                        dense_enter[dense_offset] = enter[semantic_index]
                    if stay[semantic_index] != 0.0:
                        dense_stay[dense_offset] = stay[semantic_index]
                local_stop_event_count += int(event_count)
                if balanced_stop_objective:
                    (release, release_event_count) = _stop_control_release_weights(
                        source, semantic_steps
                    )
                    for semantic_index, dense_offset in enumerate(semantic_offsets):
                        if release[semantic_index] != 0.0:
                            dense_release[dense_offset] = release[semantic_index]
                    local_stop_release_event_count += int(release_event_count)
            stop_enter_dense_weights.append(dense_enter)
            stop_stay_dense_weights.append(dense_stay)
            stop_release_dense_weights.append(dense_release)
        global_stop_event_count = torch.tensor(
            float(local_stop_event_count), device=self.device, dtype=torch.float32
        )
        if distributed and stop_objective_enabled:
            dist.all_reduce(global_stop_event_count, op=dist.ReduceOp.SUM)
        global_stop_release_event_count = torch.tensor(
            float(local_stop_release_event_count), device=self.device, dtype=torch.float32
        )
        if distributed and balanced_stop_objective:
            dist.all_reduce(global_stop_release_event_count, op=dist.ReduceOp.SUM)
        stop_events_present = stop_objective_enabled and float(global_stop_event_count.item()) > 0.0
        stop_release_events_present = (
            balanced_stop_objective and float(global_stop_release_event_count.item()) > 0.0
        )
        model = self.accelerator.unwrap_model(self.model)
        if not isinstance(model, MotionBranch):
            raise TypeError(f"Expected MotionBranch, got {type(model).__name__}")
        if not model.streaming_qwen_enabled:
            raise RuntimeError("Movens-Live optimizer requires the Qwen-native streaming branch")
        text_config = getattr(model.vlm_model.config, "text_config", model.vlm_model.config)
        max_context_tokens = int(getattr(text_config, "max_position_embeddings", 0))
        context_reserve_tokens = int(
            getattr(self.train_cfg, "dynamic_source_context_reserve_tokens", 128)
        )
        if dynamic_source_refill:
            slot_plan = build_dynamic_source_slot_plan(
                sources,
                slot_count=source_slot_capacity,
                semantic_cadence=int(model.action_exec_horizon),
                max_context_tokens=max_context_tokens,
                context_reserve_tokens=context_reserve_tokens,
            )
        else:
            slot_plan = DynamicSourceSlotPlan(
                assignments_by_slot=tuple(
                    (
                        (
                            SourceSlotAssignment(
                                source_index=slot, start_step=0, end_step=len(step_lists[slot])
                            ),
                        )
                        for slot in range(source_slot_capacity)
                    )
                ),
                dense_steps=max((len(steps) for steps in step_lists)),
                active_slot_steps=sum((len(steps) for steps in step_lists)),
                source_refills=0,
            )
        local_max_steps = int(slot_plan.dense_steps)
        global_max_steps = self._global_max_stream_steps(local_max_steps)
        active_offsets = active_source_schedule_offsets(
            slot_plan, global_max_steps, device=self.device, distributed=distributed
        )
        global_active_steps = len(active_offsets)
        expected_lengths = self._expected_cache_lengths(step_lists, max_cache_tokens=0)
        slot_assignment_positions = [0] * source_slot_capacity
        bound_source_indices = [
            slot_assignments[0].source_index for slot_assignments in slot_plan.assignments_by_slot
        ]
        source_ids = [pool_source_ids[index] for index in bound_source_indices]
        from movens_live.distributed_failure import update_context

        update_context(
            source_group_start_step=int(global_step_start),
            source_pool_source_ids=list(pool_source_ids),
        )
        cache = self._begin_source_cache(source_ids)
        if not isinstance(cache, QwenStreamingKVCache):
            raise TypeError(f"Expected QwenStreamingKVCache, got {type(cache).__name__}")
        self._at_source_group_boundary = False
        self._last_source_group_complete = False
        self._last_cache_state = "live_qwen_source"
        if int(self.train_cfg.qwen_kv_gradient_horizon_windows) != 1:
            raise ValueError(
                "Dense-window optimizer accumulation requires Qwen KV gradient horizon=1"
            )
        self.optimizer.zero_grad()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        dense_step_limit = global_active_steps
        if max_optimizer_events is not None:
            dense_step_limit = min(
                dense_step_limit, int(max_optimizer_events) * dense_window_accumulation
            )
        emitted = 0
        reused_condition: dict[str, torch.Tensor] | None = None
        source_group_metric_row: torch.Tensor | None = None
        source_group_speech_metric = torch.zeros(4, device=self.device)
        optimizer_metric_row: torch.Tensor | None = None
        optimizer_speech_metric = torch.zeros(4, device=self.device)
        from movens_live.training.speech_optimizer import (
            prepare_qa_update,
            split_gradient_parameters,
            clip_qa_gradients,
        )

        (body_parameters, qa_parameters) = split_gradient_parameters(self.optimizer)
        optimizer_has_qa_targets = False
        optimizer_group_started = 0.0
        active_sync_stack: ExitStack | None = None
        completed_source_indices: set[int] = set()
        try:
            self.global_step = int(global_step_start)
            self.local_step = int(local_step)
            for active_index, step_offset in enumerate(active_offsets[:dense_step_limit]):
                group_start = active_index // dense_window_accumulation * dense_window_accumulation
                group_end = min(group_start + dense_window_accumulation, dense_step_limit)
                group_size = group_end - group_start
                optimizer_boundary = active_index + 1 == group_end
                if active_index == group_start:
                    optimizer_group_started = time.perf_counter()
                reset_rows = [False] * source_slot_capacity
                slot_source_indices: list[int | None] = []
                slot_local_offsets: list[int | None] = []
                parallel_steps: list[dict[str, Any] | None] = []
                for slot, slot_assignments in enumerate(slot_plan.assignments_by_slot):
                    position = slot_assignment_positions[slot]
                    assignment = slot_assignments[position]
                    if (
                        assignment.end_step <= step_offset
                        and assignment.source_index not in completed_source_indices
                    ):
                        observed = int(cache.logical_window_counts[slot])
                        expected = int(expected_lengths[assignment.source_index])
                        if observed != expected:
                            raise RuntimeError(
                                f"A recycled Qwen slot did not finish its outgoing source: slot={slot} source={pool_source_ids[assignment.source_index]} cache={observed} expected={expected}"
                            )
                        completed_source_indices.add(assignment.source_index)
                    if position + 1 < len(slot_assignments):
                        next_assignment = slot_assignments[position + 1]
                        if next_assignment.start_step < step_offset:
                            raise RuntimeError(
                                f"Dynamic source scheduler skipped a slot assignment at step {step_offset}"
                            )
                        if next_assignment.start_step == step_offset:
                            position += 1
                            slot_assignment_positions[slot] = position
                            assignment = next_assignment
                            bound_source_indices[slot] = assignment.source_index
                            source_ids[slot] = pool_source_ids[assignment.source_index]
                            reset_rows[slot] = True
                    if assignment.start_step <= step_offset < assignment.end_step:
                        local_offset = step_offset - assignment.start_step
                        slot_source_indices.append(assignment.source_index)
                        slot_local_offsets.append(local_offset)
                        parallel_steps.append(step_lists[assignment.source_index][local_offset])
                    else:
                        slot_source_indices.append(None)
                        slot_local_offsets.append(None)
                        parallel_steps.append(None)
                if any(reset_rows):
                    if not isinstance(cache, QwenStreamingKVCache):
                        raise TypeError("Dynamic source refill requires native Qwen slots")
                    cache.rebind_rows(source_ids, reset_rows)
                source_completions_this_step = sum(
                    (
                        assignment.end_step == step_offset + 1
                        for slot_assignments in slot_plan.assignments_by_slot
                        for assignment in slot_assignments
                    )
                )
                source_refills_this_step = sum(reset_rows)
                active_values = [step is not None for step in parallel_steps]
                real_update_values = {
                    bool(step["update_semantic_cache"])
                    for step in parallel_steps
                    if step is not None
                }
                if len(real_update_values) > 1:
                    raise RuntimeError(
                        f"Dense source batch lost its shared Qwen cadence at offset={step_offset}: {real_update_values}"
                    )
                semantic_update = (
                    next(iter(real_update_values))
                    if real_update_values
                    else step_offset % int(model.action_exec_horizon) == 0
                )
                active = torch.tensor(active_values, device=self.device, dtype=torch.float32)
                model_steps = list(parallel_steps)
                dummy_all_padding = not any(active_values)
                cache_before_dummy = cache
                logical_before = cache.logical_window_counts
                if dummy_all_padding:
                    dummy_source_index = bound_source_indices[0]
                    dummy_step = next(
                        (
                            step
                            for step in step_lists[dummy_source_index]
                            if bool(step["update_semantic_cache"]) == semantic_update
                        ),
                        None,
                    )
                    if dummy_step is None:
                        raise RuntimeError("Cannot build a cadence-matched padding forward")
                    model_steps[0] = dummy_step
                    cache = model.begin_source(source_ids)
                active_sync_stack = ExitStack()
                if not optimizer_boundary:
                    active_sync_stack.enter_context(self.accelerator.no_sync(self.model))
                with self.accelerator.autocast():
                    model_owner = self.accelerator.unwrap_model(self.model)
                    speech_rows = [
                        sources[index] if index is not None else None
                        for index in slot_source_indices
                    ]
                    speech_mode = bind_speech_batch(
                        model_owner,
                        speech_rows,
                        [int((offset or 0) // 20) for offset in slot_local_offsets],
                        device=self.device,
                        auxiliary=semantic_update,
                        positive_weight=getattr(
                            self.train_cfg, "speech_reply_positive_weight", 8.0
                        ),
                        padding_source=sources[bound_source_indices[0]]
                        if dummy_all_padding
                        else None,
                    )
                    from movens_live.distributed_failure import update_context

                    update_context(
                        source_ids=list(source_ids),
                        logical_window_counts=list(cache.logical_window_counts),
                        body_cache_tokens=int(cache.token_count),
                        qa_cache_tokens=int(cache.qa_cache.token_count) if cache.qa_cache else 0,
                    )
                    (losses, cache) = self._forward_stream_batch(
                        self.model,
                        source_ids,
                        model_steps,
                        cache,
                        self.flow_random_sampler,
                        reused_condition=None if semantic_update else reused_condition,
                    )
                    local_reply_sum = (losses["speech_reply_loss"] * active).sum()
                    local_qa_sum = losses["speech_qa_loss_sum"]
                    local_qa_correct = losses["speech_qa_token_correct"]
                    local_qa_count = losses["speech_qa_token_count"]
                    if (
                        speech_mode
                        and semantic_update
                        and any(model_owner.speech_answer_targets)
                        and (float(local_qa_count.detach()) <= 0)
                    ):
                        raise RuntimeError(
                            "speech has answer targets but zero supervised tokens; refusing to train"
                        )
                    if dummy_all_padding:
                        cache = cache_before_dummy
                        cache.logical_window_counts = logical_before
                    local_action_sum = (losses["action_loss"] * active).sum()
                    local_control_sum = (losses["control_loss"] * active).sum()
                    if semantic_update and stop_events_present:
                        stop_enter_factors = torch.tensor(
                            [
                                stop_enter_dense_weights[source_index].get(int(local_offset), 0.0)
                                if source_index is not None and local_offset is not None
                                else 0.0
                                for (source_index, local_offset) in zip(
                                    slot_source_indices, slot_local_offsets
                                )
                            ],
                            device=self.device,
                            dtype=torch.float32,
                        )
                        stop_stay_factors = torch.tensor(
                            [
                                stop_stay_dense_weights[source_index].get(int(local_offset), 0.0)
                                if source_index is not None and local_offset is not None
                                else 0.0
                                for (source_index, local_offset) in zip(
                                    slot_source_indices, slot_local_offsets
                                )
                            ],
                            device=self.device,
                            dtype=torch.float32,
                        )
                        stop_release_factors = torch.tensor(
                            [
                                stop_release_dense_weights[source_index].get(int(local_offset), 0.0)
                                if source_index is not None and local_offset is not None
                                else 0.0
                                for (source_index, local_offset) in zip(
                                    slot_source_indices, slot_local_offsets
                                )
                            ],
                            device=self.device,
                            dtype=torch.float32,
                        )
                        local_stop_enter_sum = (
                            losses["control_loss"] * active * stop_enter_factors
                        ).sum()
                        local_stop_stay_sum = (
                            (
                                losses["control_no_motion_loss"]
                                if balanced_stop_objective
                                else losses["control_loss"]
                            )
                            * active
                            * stop_stay_factors
                        ).sum()
                        local_stop_release_sum = (
                            losses["control_loss"] * active * stop_release_factors
                        ).sum()
                    else:
                        local_stop_enter_sum = local_control_sum * 0.0
                        local_stop_stay_sum = local_control_sum * 0.0
                        local_stop_release_sum = local_control_sum * 0.0
                    local_joint_velocity_sum = (losses["joint_velocity_loss"] * active).sum()
                    local_joint_acceleration_sum = (
                        losses["joint_acceleration_loss"] * active
                    ).sum()
                    local_root_continuity_sum = (losses["root_continuity_loss"] * active).sum()
                    local_stationary_root_height_sum = (
                        losses.get(
                            "stationary_root_height_loss", torch.zeros_like(losses["action_loss"])
                        )
                        * active
                    ).sum()
                    local_duration_mask = (
                        losses.get("motion_duration_target_mask", torch.zeros_like(active)) * active
                    )
                    local_duration_sum = (
                        losses.get("motion_duration_loss", torch.zeros_like(active)) * active
                    ).sum()
                    local_duration_mae_sum = (
                        losses.get("motion_duration_mae_seconds", torch.zeros_like(active)) * active
                    ).sum()
                    local_instruction_mask = (
                        losses.get("latest_instruction_target_mask", torch.zeros_like(active))
                        * active
                    )
                    local_instruction_sum = (
                        losses.get("latest_instruction_loss", torch.zeros_like(active)) * active
                    ).sum()
                    local_instruction_token_correct = (
                        losses.get("latest_instruction_token_correct", torch.zeros_like(active))
                        * active
                    ).sum()
                    local_instruction_token_count = (
                        losses.get("latest_instruction_token_count", torch.zeros_like(active))
                        * active
                    ).sum()
                    local_memory_mask = (
                        losses.get("instruction_memory_target_mask", torch.zeros_like(active))
                        * active
                    )
                    local_memory_sum = (
                        losses.get("instruction_memory_loss", torch.zeros_like(active)) * active
                    ).sum()
                    local_memory_token_correct = (
                        losses.get("instruction_memory_token_correct", torch.zeros_like(active))
                        * active
                    ).sum()
                    local_memory_token_count = (
                        losses.get("instruction_memory_token_count", torch.zeros_like(active))
                        * active
                    ).sum()
                    normalizer_row = torch.stack(
                        [
                            active.sum(),
                            local_duration_mask.sum(),
                            local_instruction_token_count,
                            local_memory_token_count,
                            local_qa_count.detach(),
                        ]
                    ).detach()
                    if distributed:
                        dist.all_reduce(normalizer_row, op=dist.ReduceOp.SUM)
                    global_active = normalizer_row[0]
                    global_duration_count = normalizer_row[1]
                    global_instruction_token_count = normalizer_row[2]
                    global_memory_token_count = normalizer_row[3]
                    global_qa_token_count = normalizer_row[4]
                    optimizer_has_qa_targets |= int(global_qa_token_count.item()) > 0
                    if int(global_active.item()) <= 0:
                        raise RuntimeError("Globally aligned stream position has no active source")
                    ddp_scale = float(self.accelerator.num_processes) / float(
                        global_source_capacity
                    )
                    objective = ddp_scale * (
                        local_action_sum
                        + control_weight * local_control_sum
                        + joint_velocity_weight * local_joint_velocity_sum
                        + joint_acceleration_weight * local_joint_acceleration_sum
                        + root_continuity_weight * local_root_continuity_sum
                        + stationary_root_height_weight * local_stationary_root_height_sum
                    )
                    if stop_events_present:
                        stop_ddp_scale = (
                            float(self.accelerator.num_processes)
                            * source_pool_scale
                            / global_stop_event_count
                        )
                        objective = objective + stop_ddp_scale * (
                            stop_enter_weight * local_stop_enter_sum
                            + stop_stay_weight * local_stop_stay_sum
                        )
                    if stop_release_events_present:
                        release_ddp_scale = (
                            float(self.accelerator.num_processes)
                            * source_pool_scale
                            / global_stop_release_event_count
                        )
                        objective = (
                            objective
                            + stop_release_weight * release_ddp_scale * local_stop_release_sum
                        )
                    if int(global_duration_count.item()) > 0:
                        duration_ddp_scale = (
                            float(self.accelerator.num_processes) / global_duration_count
                        )
                        objective = (
                            objective
                            + motion_duration_weight * duration_ddp_scale * local_duration_sum
                        )
                    if int(global_instruction_token_count.item()) > 0:
                        instruction_ddp_scale = (
                            float(self.accelerator.num_processes) / global_instruction_token_count
                        )
                        objective = (
                            objective
                            + latest_instruction_weight
                            * instruction_ddp_scale
                            * local_instruction_sum
                        )
                    if int(global_memory_token_count.item()) > 0:
                        memory_ddp_scale = (
                            float(self.accelerator.num_processes) / global_memory_token_count
                        )
                        objective = (
                            objective
                            + instruction_memory_weight * memory_ddp_scale * local_memory_sum
                        )
                    if speech_mode and semantic_update:
                        objective = (
                            objective
                            + float(getattr(self.train_cfg, "speech_reply_loss_weight", 0.0))
                            * ddp_scale
                            * local_reply_sum
                        )
                        if int(global_qa_token_count.item()) > 0:
                            objective = (
                                objective
                                + float(getattr(self.train_cfg, "speech_qa_loss_weight", 0.0))
                                * float(self.accelerator.num_processes)
                                * local_qa_sum
                                / global_qa_token_count
                            )
                    anchor_loss = losses.get("control_token_anchor_loss")
                    if anchor_loss is not None:
                        objective = (
                            objective
                            + float(getattr(model, "control_token_anchor_weight", 0.0))
                            * anchor_loss
                        )
                objective = objective / float(group_size)
                self.accelerator.backward(objective)
                active_sync_stack.close()
                active_sync_stack = None
                cache.detach()
                reused_condition = self._detach_reused_condition(self._last_forward_condition)
                model._latest_reusable_condition = reused_condition
                if optimizer_boundary:
                    prepare_qa_update(self.optimizer, has_targets=optimizer_has_qa_targets)
                    optimizer_has_qa_targets = False
                    max_grad_norm = getattr(self.train_cfg, "max_grad_norm", None)
                    if max_grad_norm is not None:
                        grad_norm = self.accelerator.clip_grad_norm_(
                            body_parameters, float(max_grad_norm)
                        )
                    else:
                        grad_norm = torch.as_tensor(
                            self.get_total_grad_norm(body_parameters), device=self.device
                        )
                    clip_qa_gradients(qa_parameters)
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()
                semantic_active = active * losses["semantic_update_mask"].detach()
                local_correct = (losses["control_correct"].detach() * semantic_active).sum()
                local_entropy = (losses["control_entropy"].detach() * semantic_active).sum()
                local_probability = (
                    losses["control_probabilities"].detach() * semantic_active.unsqueeze(-1)
                ).sum(dim=0)
                phase_one_hot = F.one_hot(losses["control_labels"], num_classes=3).to(
                    dtype=active.dtype
                )
                phase_count = (phase_one_hot * semantic_active.unsqueeze(-1)).sum(dim=0)
                phase_correct = (
                    phase_one_hot
                    * losses["control_correct"].detach().unsqueeze(-1)
                    * semantic_active.unsqueeze(-1)
                ).sum(dim=0)
                dense_phase_count = (phase_one_hot * active.unsqueeze(-1)).sum(dim=0)
                dense_phase_action = (
                    phase_one_hot
                    * losses["action_loss"].detach().unsqueeze(-1)
                    * active.unsqueeze(-1)
                ).sum(dim=0)
                mode_ids = {
                    "turn-taking": 0,
                    "interruption": 1,
                    "emergency-stop": 2,
                    "safe-hold": 3,
                    "backchannel": 4,
                    "hesitation": 5,
                    "pause": 6,
                }
                interaction_indices = torch.tensor(
                    [
                        mode_ids.get(str(step.get("interaction_mode", "turn-taking")), 0)
                        if step is not None
                        else 0
                        for step in parallel_steps
                    ],
                    device=self.device,
                    dtype=torch.long,
                )
                interaction_one_hot = F.one_hot(interaction_indices, num_classes=7).to(
                    dtype=active.dtype
                )
                interaction_count = (interaction_one_hot * active.unsqueeze(-1)).sum(dim=0)
                interaction_action = (
                    interaction_one_hot
                    * losses["action_loss"].detach().unsqueeze(-1)
                    * active.unsqueeze(-1)
                ).sum(dim=0)
                interaction_control = (
                    interaction_one_hot
                    * losses["control_loss"].detach().unsqueeze(-1)
                    * semantic_active.unsqueeze(-1)
                ).sum(dim=0)
                interaction_correct = (
                    interaction_one_hot
                    * losses["control_correct"].detach().unsqueeze(-1)
                    * semantic_active.unsqueeze(-1)
                ).sum(dim=0)
                interaction_semantic_count = (
                    interaction_one_hot * semantic_active.unsqueeze(-1)
                ).sum(dim=0)
                metric_row = torch.stack(
                    [
                        local_action_sum.detach(),
                        local_control_sum.detach(),
                        local_joint_velocity_sum.detach(),
                        local_joint_acceleration_sum.detach(),
                        local_root_continuity_sum.detach(),
                        local_stationary_root_height_sum.detach(),
                        local_correct,
                        local_entropy,
                        *local_probability.unbind(),
                        *phase_correct.unbind(),
                        *phase_count.unbind(),
                        active.sum(),
                        semantic_active.sum(),
                        (
                            losses.get("cross_phase_frames", torch.zeros_like(active)).detach()
                            * active
                        ).sum(),
                        (
                            losses.get("supervised_phase_frames", torch.zeros_like(active)).detach()
                            * active
                        ).sum(),
                        (
                            losses.get("control_transition", torch.zeros_like(active)).detach()
                            * active
                        ).sum(),
                        *dense_phase_action.unbind(),
                        *dense_phase_count.unbind(),
                        local_duration_sum.detach(),
                        local_duration_mae_sum.detach(),
                        local_duration_mask.sum().detach(),
                        local_instruction_sum.detach(),
                        local_instruction_token_correct.detach(),
                        local_instruction_token_count.detach(),
                        local_instruction_mask.sum().detach(),
                        *interaction_action.unbind(),
                        *interaction_count.unbind(),
                        *interaction_control.unbind(),
                        *interaction_correct.unbind(),
                        *interaction_semantic_count.unbind(),
                        local_stop_enter_sum.detach() / float(group_size),
                        local_stop_stay_sum.detach() / float(group_size),
                        local_stop_release_sum.detach() / float(group_size),
                        torch.tensor(
                            float(source_completions_this_step),
                            device=self.device,
                            dtype=torch.float32,
                        ),
                        torch.tensor(
                            float(source_refills_this_step), device=self.device, dtype=torch.float32
                        ),
                        local_memory_sum.detach(),
                        local_memory_token_correct.detach(),
                        local_memory_token_count.detach(),
                        local_memory_mask.sum().detach(),
                    ]
                )
                if optimizer_metric_row is None:
                    optimizer_metric_row = torch.zeros_like(metric_row)
                optimizer_metric_row += metric_row
                optimizer_speech_metric += torch.stack(
                    (
                        local_reply_sum.detach(),
                        local_qa_sum.detach(),
                        local_qa_correct.detach(),
                        local_qa_count.detach(),
                    )
                )
                if not optimizer_boundary:
                    continue
                metric_row = optimizer_metric_row
                optimizer_metric_row = None
                if distributed:
                    dist.all_reduce(metric_row, op=dist.ReduceOp.SUM)
                speech_metric = optimizer_speech_metric
                optimizer_speech_metric = torch.zeros_like(speech_metric)
                if distributed:
                    dist.all_reduce(speech_metric, op=dist.ReduceOp.SUM)
                source_group_speech_metric += speech_metric
                if source_group_metric_row is None:
                    source_group_metric_row = torch.zeros_like(metric_row)
                source_group_metric_row += metric_row
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(self.device)
                local_seconds = torch.tensor(
                    time.perf_counter() - optimizer_group_started,
                    device=self.device,
                    dtype=torch.float64,
                )
                if distributed:
                    dist.all_reduce(local_seconds, op=dist.ReduceOp.MAX)
                step_seconds = float(local_seconds.item())
                count = metric_row[17].clamp_min(1.0)
                emitted += 1
                natural_boundary = active_index + 1 == global_active_steps
                budget_boundary = (
                    active_index + 1 == dense_step_limit and dense_step_limit < global_active_steps
                )
                source_group_end = natural_boundary or budget_boundary
                if natural_boundary:
                    for slot, slot_assignments in enumerate(slot_plan.assignments_by_slot):
                        final_assignment = slot_assignments[-1]
                        observed = int(cache.logical_window_counts[slot])
                        expected = int(expected_lengths[final_assignment.source_index])
                        if observed != expected:
                            raise RuntimeError(
                                f"Qwen cache did not consume a final recycled slot source: slot={slot} source={pool_source_ids[final_assignment.source_index]} cache={observed} expected={expected}"
                            )
                        completed_source_indices.add(final_assignment.source_index)
                    if len(completed_source_indices) != source_pool_size:
                        raise RuntimeError(
                            f"Dynamic source arena lost or duplicated sources: completed={len(completed_source_indices)} expected={source_pool_size}"
                        )
                    cursor = getattr(self, "_source_cursor", None)
                    if cursor is not None:
                        cursor.commit(pool_source_ids, global_step_start + emitted)
                local_peak_gb = (
                    float(torch.cuda.max_memory_allocated(self.device)) / float(1024**3)
                    if self.device.type == "cuda" and torch.cuda.is_available()
                    else 0.0
                )
                memory_gib = torch.tensor(
                    [
                        local_peak_gb,
                        float(torch.cuda.memory_allocated(self.device)) / 1024**3
                        if self.device.type == "cuda"
                        else 0.0,
                        float(torch.cuda.memory_reserved(self.device)) / 1024**3
                        if self.device.type == "cuda"
                        else 0.0,
                    ],
                    device=self.device,
                    dtype=torch.float64,
                )
                if distributed:
                    dist.all_reduce(memory_gib, op=dist.ReduceOp.MAX)
                peak = memory_gib[0]
                self.global_step = int(global_step_start + emitted)
                self._at_source_group_boundary = source_group_end
                self._last_source_group_complete = source_group_end
                self._last_boundary_reason = (
                    "natural_source_end"
                    if natural_boundary
                    else "training_budget_stop"
                    if budget_boundary
                    else "in_source_window"
                )
                self._last_cache_state = (
                    "empty_source_boundary"
                    if source_group_end
                    else "live_qwen_source_between_window_updates"
                )
                cache_tokens = float(cache.token_count)
                cache_valid_tokens = float(
                    max(cache.resolved_logical_token_counts(), default=0)
                    if isinstance(cache, QwenStreamingKVCache)
                    else max(cache.sequence_lengths, default=0)
                )
                cache_garbage_tokens = max(cache_tokens - cache_valid_tokens, 0.0)
                cache_compactions = float(
                    cache.compaction_count if isinstance(cache, QwenStreamingKVCache) else 0
                )
                cache_reclaimed_tokens = float(
                    cache.reclaimed_token_count if isinstance(cache, QwenStreamingKVCache) else 0
                )
                if source_group_end:
                    model._latest_reusable_condition = None
                    del cache
                    cache = None
                base_loss = (
                    metric_row[0]
                    + control_weight * metric_row[1]
                    + joint_velocity_weight * metric_row[2]
                    + joint_acceleration_weight * metric_row[3]
                    + root_continuity_weight * metric_row[4]
                    + stationary_root_height_weight * metric_row[5]
                ).div(count)
                duration_count = metric_row[30]
                duration_mean = metric_row[28] / duration_count.clamp_min(1.0)
                instruction_count = metric_row[34]
                instruction_mean = metric_row[31] / metric_row[33].clamp_min(1.0)
                memory_target_count = metric_row[78]
                memory_mean = metric_row[75] / metric_row[77].clamp_min(1.0)
                total_step_loss = base_loss + motion_duration_weight * duration_mean
                stop_enter_mean = metric_row[70] / global_stop_event_count.clamp_min(1.0)
                stop_stay_mean = metric_row[71] / global_stop_event_count.clamp_min(1.0)
                stop_release_mean = metric_row[72] / global_stop_release_event_count.clamp_min(1.0)
                if stop_events_present:
                    total_step_loss = total_step_loss + (
                        stop_enter_weight * stop_enter_mean + stop_stay_weight * stop_stay_mean
                    )
                if stop_release_events_present:
                    total_step_loss = total_step_loss + stop_release_weight * stop_release_mean
                if float(instruction_count.item()) > 0.0:
                    total_step_loss = total_step_loss + latest_instruction_weight * instruction_mean
                if float(memory_target_count.item()) > 0.0:
                    total_step_loss = total_step_loss + instruction_memory_weight * memory_mean
                total_step_loss = total_step_loss + (
                    float(getattr(self.train_cfg, "speech_reply_loss_weight", 0.0))
                    * speech_metric[0]
                    / count
                    + float(getattr(self.train_cfg, "speech_qa_loss_weight", 0.0))
                    * speech_metric[1]
                    / speech_metric[3].clamp_min(1.0)
                )
                step_metrics = {
                    "lr_act": self.lr,
                    "lr_control": next(
                        (
                            float(group["lr"])
                            for group in self.optimizer.param_groups
                            if group.get("group_name") == "control_head"
                        ),
                        self.lr,
                    ),
                    "grad_norm_act": grad_norm,
                    "loss": float(total_step_loss.item()),
                    "loss_action": float((metric_row[0] / count).item()),
                    "speech_reply_loss": float((speech_metric[0] / count).item())
                    if float(speech_metric[0].item()) != 0.0
                    else 0.0,
                    "speech_qa_loss": float(
                        (speech_metric[1] / speech_metric[3].clamp_min(1.0)).item()
                    )
                    if float(speech_metric[3].item()) > 0.0
                    else 0.0,
                    "speech_qa_token_accuracy": float(
                        (speech_metric[2] / speech_metric[3].clamp_min(1.0)).item()
                    )
                    if float(speech_metric[3].item()) > 0.0
                    else 0.0,
                    "speech_qa_target_tokens": float(speech_metric[3].item()),
                    **self._control_log_metrics(metric_row),
                    "loss_smooth_joint_velocity": float((metric_row[2] / count).item()),
                    "loss_smooth_joint_acceleration": float((metric_row[3] / count).item()),
                    "loss_smooth_root_continuity": float((metric_row[4] / count).item()),
                    "loss_stationary_root_height": float((metric_row[5] / count).item()),
                    "loss_stop_enter": float(stop_enter_mean.item()),
                    "loss_stop_stay": float(stop_stay_mean.item()),
                    "loss_stop_release": float(stop_release_mean.item()),
                    "loss_smooth_weighted": float(
                        (
                            joint_velocity_weight * metric_row[2]
                            + joint_acceleration_weight * metric_row[3]
                            + root_continuity_weight * metric_row[4]
                        )
                        .div(count)
                        .item()
                    ),
                    "control_condition_soft": float(model.control_condition_train_mode == "soft"),
                    "control_condition_straight_through": float(
                        model.control_condition_train_mode == "straight_through"
                    ),
                    "control_condition_hard": float(model.control_condition_train_mode == "hard"),
                    "source_step_seconds": step_seconds,
                    "active_windows_per_second": float(
                        metric_row[17].item() / max(step_seconds, 1e-09)
                    ),
                    "sources_per_second": float(metric_row[73].item() / max(step_seconds, 1e-09)),
                    "source_refills_per_second": float(
                        metric_row[74].item() / max(step_seconds, 1e-09)
                    ),
                    "qwen_cache_tokens": cache_tokens,
                    "qwen_cache_valid_tokens": cache_valid_tokens,
                    "qwen_cache_garbage_ratio": float(
                        cache_garbage_tokens / max(cache_tokens, 1.0)
                    ),
                    "qwen_cache_compactions": cache_compactions,
                    "qwen_cache_reclaimed_tokens": cache_reclaimed_tokens,
                    "max_gpu_memory_gb": float(peak.item()),
                    "gpu_memory_allocated_gib": float(memory_gib[1].item()),
                    "gpu_memory_reserved_gib": float(memory_gib[2].item()),
                    "effective_sources_per_gpu": float(
                        metric_row[17].item()
                        / float(group_size)
                        / float(self.accelerator.num_processes)
                    ),
                    "optimizer_batch_fill_ratio": float(
                        metric_row[17].item() / float(group_size * global_source_capacity)
                    ),
                    "cross_phase_target_frames": float(metric_row[19].item()),
                    "phase_consistent_target_frames": float(metric_row[20].item()),
                    "control_transition_windows": float(metric_row[21].item()),
                    "stream_window_offset": float(step_offset),
                    "semantic_update": float(semantic_update),
                    "dense_windows_per_optimizer_step": float(group_size),
                    "dynamic_source_refill": float(dynamic_source_refill),
                    "source_pool_size_per_gpu": float(source_pool_size),
                    "source_pool_planned_fill_ratio": float(slot_plan.fill_ratio),
                }
                for phase_name, phase_index in (("listen", 0), ("motion", 1), ("idle", 2)):
                    phase_denominator = metric_row[25 + phase_index]
                    if float(phase_denominator.item()) > 0.0:
                        step_metrics[f"loss_action_{phase_name}"] = float(
                            (metric_row[22 + phase_index] / phase_denominator).item()
                        )
                if float(duration_count.item()) > 0.0:
                    step_metrics["loss_motion_duration"] = float(duration_mean.item())
                    step_metrics["motion_duration_mae_seconds"] = float(
                        (metric_row[29] / duration_count).item()
                    )
                    step_metrics["motion_duration_target_samples"] = float(duration_count.item())
                if float(instruction_count.item()) > 0.0:
                    step_metrics["loss_latest_instruction"] = float(instruction_mean.item())
                    step_metrics["latest_instruction_token_accuracy"] = float(
                        (metric_row[32] / metric_row[33].clamp_min(1.0)).item()
                    )
                    step_metrics["latest_instruction_target_samples"] = float(
                        instruction_count.item()
                    )
                if float(memory_target_count.item()) > 0.0:
                    step_metrics["loss_instruction_memory"] = float(memory_mean.item())
                    step_metrics["instruction_memory_token_accuracy"] = float(
                        (metric_row[76] / metric_row[77].clamp_min(1.0)).item()
                    )
                    step_metrics["instruction_memory_target_samples"] = float(
                        memory_target_count.item()
                    )
                for mode_name, mode_index in (
                    ("turn_taking", 0),
                    ("interruption", 1),
                    ("emergency_stop", 2),
                    ("safe_hold", 3),
                    ("backchannel", 4),
                    ("hesitation", 5),
                    ("pause", 6),
                ):
                    mode_denominator = metric_row[42 + mode_index]
                    if float(mode_denominator.item()) > 0.0:
                        step_metrics[f"loss_action_{mode_name}"] = float(
                            (metric_row[35 + mode_index] / mode_denominator).item()
                        )
                    mode_semantic = metric_row[63 + mode_index]
                    if float(mode_semantic.item()) > 0.0:
                        step_metrics[f"loss_control_{mode_name}"] = float(
                            (metric_row[49 + mode_index] / mode_semantic).item()
                        )
                        step_metrics[f"control_accuracy_{mode_name}"] = float(
                            (metric_row[56 + mode_index] / mode_semantic).item()
                        )
                if natural_boundary:
                    if source_group_metric_row is None:
                        raise AssertionError("Missing complete source-group metrics")
                    group_count = source_group_metric_row[17].clamp_min(1.0)
                    group_duration_count = source_group_metric_row[30]
                    group_instruction_count = source_group_metric_row[34]
                    group_memory_target_count = source_group_metric_row[78]
                    group_total = (
                        source_group_metric_row[0]
                        + control_weight * source_group_metric_row[1]
                        + joint_velocity_weight * source_group_metric_row[2]
                        + joint_acceleration_weight * source_group_metric_row[3]
                        + root_continuity_weight * source_group_metric_row[4]
                        + stationary_root_height_weight * source_group_metric_row[5]
                    ) / group_count
                    if stop_events_present:
                        group_total = group_total + (
                            stop_enter_weight
                            * source_group_metric_row[70]
                            / global_stop_event_count
                            + stop_stay_weight
                            * source_group_metric_row[71]
                            / global_stop_event_count
                        )
                    if stop_release_events_present:
                        group_total = (
                            group_total
                            + stop_release_weight
                            * source_group_metric_row[72]
                            / global_stop_release_event_count
                        )
                    if float(group_duration_count.item()) > 0.0:
                        group_total = group_total + motion_duration_weight * (
                            source_group_metric_row[28] / group_duration_count
                        )
                    if float(group_instruction_count.item()) > 0.0:
                        group_total = group_total + latest_instruction_weight * (
                            source_group_metric_row[31] / source_group_metric_row[33].clamp_min(1.0)
                        )
                    if float(group_memory_target_count.item()) > 0.0:
                        group_total = group_total + instruction_memory_weight * (
                            source_group_metric_row[75] / source_group_metric_row[77].clamp_min(1.0)
                        )
                    step_metrics["loss_source_group"] = float(
                        (
                            group_total
                            + float(getattr(self.train_cfg, "speech_reply_loss_weight", 0.0))
                            * source_group_speech_metric[0]
                            / group_count
                            + float(getattr(self.train_cfg, "speech_qa_loss_weight", 0.0))
                            * source_group_speech_metric[1]
                            / source_group_speech_metric[3].clamp_min(1.0)
                        ).item()
                    )
                yield (True, step_metrics, source_group_end)
        finally:
            if active_sync_stack is not None:
                active_sync_stack.close()
            if cache is not None:
                del cache
            model._latest_reusable_condition = None
            histories = getattr(self, "_relative_instruction_histories", {})
            for source_id in pool_source_ids:
                histories.pop(source_id, None)

    def training_step(self, batch: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        del batch
        raise RuntimeError(
            "Full-duplex training requires the globally aligned dense-action iterator; scripts/train.py must consume iter_optimizer_steps()."
        )

    def _write_full_duplex_boundary_marker(
        self, checkpoint_dir: str | None, *, global_step: int
    ) -> None:
        if checkpoint_dir is not None and self.accelerator.is_main_process:
            continuous_data_identity = _active_continuous_data_contract_identity()
            marker_path = os.path.join(checkpoint_dir, "full_duplex_source_boundary.json")
            temporary_marker_path = marker_path + ".partial"
            with open(temporary_marker_path, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "global_step": int(global_step),
                        "training_stage": int(getattr(self.train_cfg, "stage", 0)),
                        "stage2_data_cursor": self._stage2_data_cursor(),
                        "stage0_data_cursor": self._source_cursor.state_dict(
                            complete=getattr(self, "_last_boundary_reason", "")
                            == "natural_source_end"
                        )
                        if getattr(self, "_source_cursor", None) is not None
                        else None,
                        "stage2_sampling": {
                            "motion": float(getattr(self.train_cfg, "stage2_motion_fraction", 0.7)),
                            "transition": float(
                                getattr(self.train_cfg, "stage2_transition_fraction", 0.2)
                            ),
                            "source_pool_per_rank": int(
                                getattr(self.train_cfg, "stage2_source_batch_size", 16)
                            ),
                        },
                        "full_duplex_semantics_version": int(24),
                        "architecture": "movens_qwen_native_kv_serial_control",
                        "online_raw_audio": True,
                        "semantic_memory": "qwen_dynamic_cache",
                        "action_streaming_memory": False,
                        "serial_control_conditioning": True,
                        "control_condition_train_mode": str(
                            self.model_cfg.control_condition_train_mode
                        ),
                        "control_condition_inference_mode": str(
                            self.model_cfg.control_condition_inference_mode
                        ),
                        "control_condition_source": "predicted_no_ground_truth",
                        "joint_velocity_loss_weight": float(
                            self.train_cfg.joint_velocity_loss_weight
                        ),
                        "joint_acceleration_loss_weight": float(
                            self.train_cfg.joint_acceleration_loss_weight
                        ),
                        "root_continuity_loss_weight": float(
                            self.train_cfg.root_continuity_loss_weight
                        ),
                        "stationary_root_height_loss_weight": float(
                            getattr(self.train_cfg, "stationary_root_height_loss_weight", 0.0)
                        ),
                        "stop_enter_loss_weight": float(
                            getattr(self.train_cfg, "stop_enter_loss_weight", 0.0)
                        ),
                        "stop_stay_loss_weight": float(
                            getattr(self.train_cfg, "stop_stay_loss_weight", 0.0)
                        ),
                        "stop_release_loss_weight": float(
                            getattr(self.train_cfg, "stop_release_loss_weight", 0.0)
                        ),
                        "control_post_idle_sampling": str(
                            getattr(
                                getattr(self.cfg, "data", None),
                                "control_post_idle_sampling",
                                "legacy_uniform",
                            )
                        ),
                        "motion_duration_loss_weight": float(
                            getattr(self.train_cfg, "motion_duration_loss_weight", 0.0)
                        ),
                        "motion_duration_prediction": bool(
                            getattr(self.model_cfg, "predict_motion_duration", False)
                        ),
                        "latest_instruction_loss_weight": float(
                            getattr(self.train_cfg, "latest_instruction_loss_weight", 0.0)
                        ),
                        "instruction_recency_slots": int(
                            getattr(self.model_cfg, "instruction_recency_slots", 0)
                        ),
                        "instruction_memory_loss_weight": float(
                            getattr(self.train_cfg, "instruction_memory_loss_weight", 0.0)
                        ),
                        "latest_instruction_text_inference": False,
                        "framewise_control_targets": int(24)
                        in {12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24},
                        "rtc_reset_on_control_transition": int(24) in {12, 13, 14, 15, 16, 17, 18},
                        "rtc_preserve_on_control_transition": int(24) in {19, 20, 21, 22, 23, 24},
                        "train_infer_contract": self._movens_checkpoint_contract(),
                        "optimizer_scope": "independent_stratified_action_windows"
                        if int(getattr(self.train_cfg, "stage", 0)) == 2
                        else "one_causal_qwen_window"
                        if int(getattr(self.train_cfg, "stage", 0)) == 1
                        else "mean_of_consecutive_aligned_stream_windows"
                        if int(getattr(self.train_cfg, "dense_window_accumulation_steps", 1)) > 1
                        else "one_aligned_stream_window",
                        "optimizer_chunk_steps": int(
                            getattr(self.train_cfg, "dense_window_accumulation_steps", 1)
                        ),
                        "source_tail_loss_normalization": "fixed_global_source_capacity",
                        "source_tail_action_compute": "active_rows_only"
                        if bool(getattr(self.train_cfg, "compact_inactive_action_rows", True))
                        else "dense_padding_rows",
                        "source_slot_policy": "bounded_frozen_semantic_replay_pool"
                        if int(getattr(self.train_cfg, "stage", 0)) == 2
                        else "qwen_boundary_dynamic_refill_v1"
                        if bool(getattr(self.train_cfg, "dynamic_source_refill", True))
                        else "fixed_until_longest_source",
                        "control_head_lr_multiplier": float(
                            getattr(self.train_cfg, "control_head_lr_multiplier", 1.0)
                        ),
                        "qwen_kv_gradient_horizon_windows": int(
                            self.train_cfg.qwen_kv_gradient_horizon_windows
                        ),
                        "source_accumulation_groups": int(
                            self.train_cfg.source_accumulation_groups
                        ),
                        "effective_sources_per_gpu": int(
                            self.train_cfg.train_batch_size
                            * self.train_cfg.source_accumulation_groups
                        ),
                        "qwen_trainable_last_layers": int(
                            self.model_cfg.streaming_qwen_trainable_last_layers
                        ),
                        "qwen_train_final_norm": bool(
                            self.model_cfg.streaming_qwen_train_final_norm
                        ),
                        "qwen_gradient_checkpointing": False,
                        "action_gradient_checkpointing": bool(
                            getattr(self.train_cfg, "full_source_gradient_checkpointing", True)
                        ),
                        "cache_state": str(
                            getattr(self, "_last_cache_state", "empty_source_boundary")
                        ),
                        "source_group_complete": bool(
                            getattr(self, "_last_source_group_complete", True)
                        ),
                        "boundary_reason": str(
                            getattr(self, "_last_boundary_reason", "natural_source_end")
                        ),
                        "continuous_audio_data_contract": continuous_data_identity,
                        "data_resume": "single-pass next unread source pool; index-seeded augmentation"
                        if self.single_pass_training
                        else "committed source cursor; epoch/index-seeded CPU inputs"
                        if getattr(self, "_source_cursor", None) is not None
                        else "cache-free optimizer boundary; resume starts a new source group, and the exact DataLoader worker RNG cursor is not serialized",
                    },
                    handle,
                    indent=2,
                )
            os.replace(temporary_marker_path, marker_path)
        self.accelerator.wait_for_everyone()

    def save_checkpoint(self, global_step: int) -> str | None:
        if not bool(getattr(self, "_at_source_group_boundary", False)):
            raise RuntimeError(
                "Refusing to checkpoint outside a cache-free full-duplex optimizer boundary"
            )
        _active_continuous_data_contract_identity()
        return super().save_checkpoint(global_step)

    def _prepare_checkpoint_for_publish(self, checkpoint_dir: str, global_step: int) -> None:
        self._write_full_duplex_boundary_marker(checkpoint_dir, global_step=global_step)

    def save_best_checkpoint(self, eval_metrics: dict[str, float], global_step: int) -> str | None:
        if not bool(getattr(self, "_at_source_group_boundary", False)):
            raise RuntimeError(
                "Refusing to save a best checkpoint outside a cache-free full-duplex optimizer boundary"
            )
        return super().save_best_checkpoint(eval_metrics, global_step)

    def _prepare_best_checkpoint_for_publish(self, checkpoint_dir: str, global_step: int) -> None:
        self._write_full_duplex_boundary_marker(checkpoint_dir, global_step=global_step)

    def resume_from_checkpoint(self) -> tuple[int, str | None]:
        (initial_global_step, load_path) = super().resume_from_checkpoint()
        if os.environ.get("MOVENS_FUSED_ADAMW", "0") == "1":
            from movens_live.training.sharded_adamw import local_adam

            optimizer = local_adam(self.optimizer)
            exposed = getattr(self.optimizer, "optimizer", self.optimizer)
            for group in exposed.param_groups:
                group.update(fused=True, foreach=False)
            if not isinstance(optimizer, torch.optim.AdamW):
                raise TypeError("MOVENS_FUSED_ADAMW requires the existing AdamW optimizer")
            for group in optimizer.param_groups:
                group.update(fused=True, foreach=False)
                for parameter in group["params"]:
                    state = optimizer.state.get(parameter, {})
                    if isinstance(state.get("step"), torch.Tensor):
                        state["step"] = state["step"].to(parameter.device)
            optimizer.defaults.update(fused=True, foreach=False)
            optimizer._step_supports_amp_scaling = True
        if initial_global_step > 0 and load_path is not None:
            if not bool(self.train_cfg.resume_load_full_state):
                manifest_path = os.path.join(load_path, "movens_fused_delta_manifest.json")
                if not os.path.isfile(manifest_path):
                    raise RuntimeError(
                        "Weights-only Movens-Live initialization requires movens_fused_delta_manifest.json"
                    )
                with open(manifest_path, "r", encoding="utf-8") as handle:
                    manifest = json.load(handle)
                saved_contract = manifest.get("contract")
                exact_contract = saved_contract == self._movens_checkpoint_contract()
                legacy_v11_init = False
                if manifest.get("format") != "movens_qwen_serial_delta_v1" or not (
                    exact_contract or legacy_v11_init
                ):
                    raise RuntimeError(
                        "Weights-only Movens-Live delta/train-infer contract mismatch"
                    )
                overwatch.warning(
                    "Full-duplex weights-only loading is initialization, not resume: optimizer, scheduler, flow RNG and global_step all restart from 0."
                )
                return (0, load_path)
            marker_path = os.path.join(load_path, "full_duplex_source_boundary.json")
            if not os.path.isfile(marker_path):
                raise RuntimeError(
                    "Refusing full-state resume from a legacy full-duplex checkpoint without the continuous-cache boundary marker. Use weights-only initialization for a new Movens-Live run."
                )
            with open(marker_path, "r", encoding="utf-8") as handle:
                marker = json.load(handle)
            expected_semantics = int(24)
            if int(marker.get("full_duplex_semantics_version", 0)) != expected_semantics:
                raise RuntimeError(
                    f"Refusing full-state resume from a checkpoint whose full-duplex semantics version differs from the active version {expected_semantics}."
                )
            if marker.get("architecture") != "movens_qwen_native_kv_serial_control":
                raise RuntimeError("Refusing full-state resume from a non-Movens-Live checkpoint")
            if marker.get("train_infer_contract") != self._movens_checkpoint_contract():
                raise RuntimeError(
                    "Refusing full-state resume with a different Movens-Live base/prompt/data/model/batch contract"
                )
            if not bool(marker.get("source_group_complete", False)):
                raise RuntimeError(
                    "Refusing full-state resume outside a complete source-group boundary"
                )
            if int(marker.get("qwen_kv_gradient_horizon_windows", -1)) != int(
                self.train_cfg.qwen_kv_gradient_horizon_windows
            ):
                raise RuntimeError(
                    "Refusing full-state resume with a different Qwen KV gradient horizon"
                )
            if int(marker.get("source_accumulation_groups", -1)) != int(
                self.train_cfg.source_accumulation_groups
            ):
                raise RuntimeError(
                    "Refusing full-state resume with a different effective source accumulation geometry"
                )
            saved_control_lr_multiplier = float(marker.get("control_head_lr_multiplier", 1.0))
            active_control_lr_multiplier = float(
                getattr(self.train_cfg, "control_head_lr_multiplier", 1.0)
            )
            if not math.isclose(
                saved_control_lr_multiplier,
                active_control_lr_multiplier,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise RuntimeError(
                    "Refusing full-state resume with a different control-head optimizer LR multiplier"
                )
            current_data = _active_continuous_data_contract_identity()
            if marker.get("continuous_audio_data_contract") != current_data:
                raise RuntimeError(
                    "Refusing full-state resume from a checkpoint trained with different or unrecorded continuous-background data."
                )
            if self.single_pass_training:
                self._restore_stage2_data_cursor(marker.get("stage2_data_cursor"))
                overwatch.info(
                    "Stage 2 resumes the next unread source pool with deterministic per-source augmentation."
                )
            else:
                from movens_live.training.source_cursor import restore_checkpoint_cursor

                if restore_checkpoint_cursor(self, marker, load_path):
                    cursor = self._source_cursor
                    overwatch.info(
                        f"Committed data cursor restored: epoch={cursor.epoch} next_global_source_offset={cursor.completed * cursor.sampler.group_size}; audited_coverage_repair={self._source_cursor_migration}"
                    )
                    if self._source_cursor_migration:
                        if marker.get("boundary_reason") != "natural_source_end":
                            raise RuntimeError("Coverage repair needs a natural source boundary")
                        self._at_source_group_boundary = True
                        self._last_source_group_complete = True
                        self._last_boundary_reason = "natural_source_end"
                        self._last_cache_state = "empty_source_boundary"
                        self.global_step = initial_global_step
                        self.save_checkpoint(initial_global_step)
                        overwatch.info(
                            "Repaired source cursor persisted before the first new update."
                        )
                else:
                    overwatch.warning(
                        "Full-duplex full-state resume is cache-safe at a complete source boundary, but the exact DataLoader worker RNG cursor is not serialized."
                    )
        self._movens_source_accumulation_index = 0
        verify_dir = os.environ.get("MOVENS_ZERO1_VERIFY_SAVE_DIR")
        if verify_dir and (not (Path(verify_dir) / "verified.json").is_file()):
            self.accelerator.save_state(verify_dir)
            self.accelerator.wait_for_everyone()
            if self.accelerator.is_main_process:
                from movens_live.checkpoint_mirror import atomic_json

                atomic_json(
                    Path(verify_dir) / "verified.json",
                    dict(step=initial_global_step, state="save_verified_before_training"),
                )
            self.accelerator.wait_for_everyone()
        hold_path = os.environ.get("MOVENS_STARTUP_AUDIT_HOLD")
        if hold_path and (not (Path(hold_path) / "RELEASE").exists()):
            from movens_live.checkpoint_mirror import atomic_json

            hold = Path(hold_path)
            hold.mkdir(parents=True, exist_ok=True)
            atomic_json(
                hold / f"rank-{self.accelerator.process_index}.json",
                dict(step=initial_global_step, state="empty_cache_startup_audit_hold"),
            )
            deadline = time.monotonic() + 900
            while not (hold / "RELEASE").exists():
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        "Startup audit hold timed out; complete checkpoint preserved"
                    )
                time.sleep(0.25)
        return (initial_global_step, load_path)

    def prefetch_evaluation(self, target_step: int | None = None) -> bool:
        del target_step
        if getattr(self, "_full_duplex_eval_prefetch", None) is not None:
            return True
        loader = getattr(self, "_cpu_val_dataloader", None)
        if loader is None:
            return False
        from movens_live.eval_prefetch import EvaluationCPUPrefetch

        budget = _local_validation_batch_budget(
            int(self.train_cfg.val_num_batches), int(self.accelerator.num_processes)
        )
        self._full_duplex_eval_prefetch = EvaluationCPUPrefetch(
            iter(modality_batches(iter(loader))),
            budget,
            max_bytes=int(
                float(os.environ.get("MOVENS_EVAL_PREFETCH_GIB_PER_RANK", "2")) * 1024**3
            ),
        )
        return True

    def prepare_evaluation_cache(self, target_step: int | None = None) -> bool:
        if not self.prefetch_evaluation(target_step):
            return False
        return self._full_duplex_eval_prefetch.wait_ready()

    @torch.no_grad()
    def evaluate(self) -> dict[str, float] | None:
        if self.val_dataloader is None:
            return None
        evaluation_started = time.perf_counter()
        evaluation_data_wait = 0.0
        model = self.accelerator.unwrap_model(self.model)
        if not isinstance(model, MotionBranch):
            raise TypeError(f"Expected MotionBranch, got {type(model).__name__}")
        max_cache_tokens = (
            0 if model.streaming_qwen_enabled else int(model.streaming_memory.max_cache_tokens)
        )
        sampler = DistributedFlowRandomSampler(
            seed=int(self.cfg.seed or 0) + 7919,
            rank=int(self.accelerator.process_index),
            world_size=int(self.accelerator.num_processes),
            sigma_min=float(os.environ.get("MOVENS_FLOW_SIGMA_MIN", "0.05")),
            sigma_max=float(os.environ.get("MOVENS_FLOW_SIGMA_MAX", "1.0")),
            delay=DelaySamplingConfig.fixed(int(self.rtc_train_overlap)),
        )
        max_sources = _local_validation_batch_budget(
            int(self.train_cfg.val_num_batches), int(self.accelerator.num_processes)
        )
        overwatch.info(
            f"Full-duplex validation batching: local_source_budget={max_sources} local_batch={int(self.train_cfg.val_batch_size)} world_size={int(self.accelerator.num_processes)}"
        )
        action_sum = torch.zeros((), device=self.device)
        control_sum = torch.zeros((), device=self.device)
        joint_velocity_sum = torch.zeros((), device=self.device)
        joint_acceleration_sum = torch.zeros((), device=self.device)
        root_continuity_sum = torch.zeros((), device=self.device)
        stationary_root_height_sum = torch.zeros((), device=self.device)
        accuracy_sum = torch.zeros((), device=self.device)
        phase_action_sum = torch.zeros(3, device=self.device)
        phase_count = torch.zeros(3, device=self.device)
        duration_loss_sum = torch.zeros((), device=self.device)
        duration_mae_sum = torch.zeros((), device=self.device)
        duration_count = torch.zeros((), device=self.device)
        instruction_loss_sum = torch.zeros((), device=self.device)
        instruction_token_correct = torch.zeros((), device=self.device)
        instruction_token_count = torch.zeros((), device=self.device)
        instruction_target_count = torch.zeros((), device=self.device)
        memory_loss_sum = torch.zeros((), device=self.device)
        memory_token_correct = torch.zeros((), device=self.device)
        memory_token_count = torch.zeros((), device=self.device)
        memory_target_count = torch.zeros((), device=self.device)
        interaction_action_sum = torch.zeros(7, device=self.device)
        interaction_count = torch.zeros(7, device=self.device)
        interaction_control_sum = torch.zeros(7, device=self.device)
        interaction_correct_sum = torch.zeros(7, device=self.device)
        interaction_semantic_count = torch.zeros(7, device=self.device)
        control_event_sums = torch.zeros(22, device=self.device)
        joint_velocity_weight = float(getattr(self.train_cfg, "joint_velocity_loss_weight", 0.0))
        joint_acceleration_weight = float(
            getattr(self.train_cfg, "joint_acceleration_loss_weight", 0.0)
        )
        root_continuity_weight = float(getattr(self.train_cfg, "root_continuity_loss_weight", 0.0))
        stationary_root_height_weight = float(
            getattr(self.train_cfg, "stationary_root_height_loss_weight", 0.0)
        )
        motion_duration_weight = float(getattr(self.train_cfg, "motion_duration_loss_weight", 0.0))
        latest_instruction_weight = float(
            getattr(self.train_cfg, "latest_instruction_loss_weight", 0.0)
        )
        instruction_memory_weight = float(
            getattr(self.train_cfg, "instruction_memory_loss_weight", 0.0)
        )
        stop_enter_weight = float(getattr(self.train_cfg, "stop_enter_loss_weight", 0.0))
        stop_stay_weight = float(getattr(self.train_cfg, "stop_stay_loss_weight", 0.0))
        stop_release_weight = float(getattr(self.train_cfg, "stop_release_loss_weight", 0.0))
        balanced_stop_objective = stop_release_weight > 0.0
        stop_objective_enabled = (
            stop_enter_weight > 0.0 or stop_stay_weight > 0.0 or stop_release_weight > 0.0
        )
        stop_enter_loss_sum = torch.zeros((), device=self.device)
        stop_stay_loss_sum = torch.zeros((), device=self.device)
        stop_event_count = torch.zeros((), device=self.device)
        stop_release_loss_sum = torch.zeros((), device=self.device)
        stop_release_event_count = torch.zeros((), device=self.device)
        window_count = 0
        semantic_count = 0
        evaluated_sources = 0
        cpu_prefetch = getattr(self, "_full_duplex_eval_prefetch", None)
        self._full_duplex_eval_prefetch = None
        prefetch_status = cpu_prefetch.snapshot() if cpu_prefetch is not None else {}
        self._last_eval_used_cpu_prefetch = cpu_prefetch is not None
        validation_iterator = (
            cpu_prefetch
            if cpu_prefetch is not None
            else iter(modality_batches(self.val_dataloader))
        )
        while True:
            if max_sources >= 0 and evaluated_sources >= max_sources:
                break
            data_wait_started = time.perf_counter()
            try:
                batch = next(validation_iterator)
            except StopIteration:
                break
            evaluation_data_wait += time.perf_counter() - data_wait_started
            sources = list(batch["sources"])
            if max_sources >= 0:
                sources = sources[: max_sources - evaluated_sources]
            if not sources:
                break
            source_ids = [str(source["source_id"]) for source in sources]
            semantic_step_lists = [
                [step for step in source["steps"] if bool(step["update_semantic_cache"])]
                for source in sources
            ]
            if (
                getattr(getattr(self, "model_cfg", None), "instruction_memory_mode", "legacy")
                == "relative_window"
            ):
                from movens_live.training.staged_full_duplex import semantic_steps_with_audio_bounds

                semantic_step_lists = [semantic_steps_with_audio_bounds(s) for s in sources]
            if any((not steps for steps in semantic_step_lists)):
                raise RuntimeError("Validation source has no semantic/Qwen windows")
            cache = self._begin_source_cache(source_ids)
            stop_enter_by_source: list[list[float]] = []
            stop_stay_by_source: list[list[float]] = []
            stop_release_by_source: list[list[float]] = []
            source_control_predictions: list[list[torch.Tensor]] = [[] for _ in sources]
            for source, semantic_steps in zip(sources, semantic_step_lists):
                if stop_objective_enabled:
                    (stop_enter_weights, stop_stay_weights, source_stop_events) = (
                        _stop_control_supervision_weights(source, semantic_steps)
                    )
                    stop_event_count += float(source_stop_events)
                    if balanced_stop_objective:
                        (stop_release_weights, source_release_events) = (
                            _stop_control_release_weights(source, semantic_steps)
                        )
                        stop_release_event_count += float(source_release_events)
                    else:
                        stop_release_weights = [0.0] * len(semantic_steps)
                else:
                    stop_enter_weights = [0.0] * len(semantic_steps)
                    stop_stay_weights = [0.0] * len(semantic_steps)
                    stop_release_weights = [0.0] * len(semantic_steps)
                stop_enter_by_source.append(stop_enter_weights)
                stop_stay_by_source.append(stop_stay_weights)
                stop_release_by_source.append(stop_release_weights)
            for semantic_index in range(max((len(steps) for steps in semantic_step_lists))):
                parallel_steps = [
                    steps[semantic_index] if semantic_index < len(steps) else None
                    for steps in semantic_step_lists
                ]
                active = torch.tensor(
                    [step is not None for step in parallel_steps],
                    device=self.device,
                    dtype=torch.float32,
                )
                with self.accelerator.autocast():
                    bind_speech_batch(
                        model,
                        [
                            source if step is not None else None
                            for (source, step) in zip(sources, parallel_steps)
                        ],
                        [semantic_index] * len(sources),
                        device=self.device,
                    )
                    (losses, cache) = self._forward_stream_batch(
                        self.model,
                        source_ids,
                        parallel_steps,
                        cache,
                        sampler,
                        reused_condition=None,
                    )
                action_values = losses["action_loss"] * active
                control_values = losses["control_loss"] * active
                action_sum += action_values.sum()
                control_sum += control_values.sum()
                stop_enter_factors = torch.tensor(
                    [
                        weights[semantic_index] if semantic_index < len(weights) else 0.0
                        for weights in stop_enter_by_source
                    ],
                    device=self.device,
                    dtype=torch.float32,
                )
                stop_stay_factors = torch.tensor(
                    [
                        weights[semantic_index] if semantic_index < len(weights) else 0.0
                        for weights in stop_stay_by_source
                    ],
                    device=self.device,
                    dtype=torch.float32,
                )
                stop_release_factors = torch.tensor(
                    [
                        weights[semantic_index] if semantic_index < len(weights) else 0.0
                        for weights in stop_release_by_source
                    ],
                    device=self.device,
                    dtype=torch.float32,
                )
                stop_enter_loss_sum += (control_values * stop_enter_factors).sum()
                stop_stay_loss_sum += (
                    (
                        losses["control_no_motion_loss"]
                        if balanced_stop_objective
                        else control_values
                    )
                    * active
                    * stop_stay_factors
                ).sum()
                stop_release_loss_sum += (control_values * stop_release_factors).sum()
                joint_velocity_sum += (losses["joint_velocity_loss"] * active).sum()
                joint_acceleration_sum += (losses["joint_acceleration_loss"] * active).sum()
                root_continuity_sum += (losses["root_continuity_loss"] * active).sum()
                stationary_root_height_sum += (losses["stationary_root_height_loss"] * active).sum()
                semantic_mask = losses["semantic_update_mask"] * active
                accuracy_sum += (losses["control_correct"] * semantic_mask).sum()
                predicted_control = losses["control_probabilities"].argmax(dim=-1).detach()
                for row, step in enumerate(parallel_steps):
                    if step is None:
                        continue
                    event_mode = str(sources[row].get("interaction_mode", ""))
                    if event_mode in {
                        "emergency-stop",
                        "interruption",
                        "backchannel",
                        "hesitation",
                        "pause",
                    }:
                        source_control_predictions[row].append(predicted_control[row])
                    phase_index = {"listen": 0, "motion": 1, "idle": 2}[str(step["phase"])]
                    phase_action_sum[phase_index] += action_values[row]
                    phase_count[phase_index] += 1.0
                    interaction_index = {
                        "turn-taking": 0,
                        "interruption": 1,
                        "emergency-stop": 2,
                        "safe-hold": 3,
                        "backchannel": 4,
                        "hesitation": 5,
                        "pause": 6,
                    }.get(str(step.get("interaction_mode", "turn-taking")), 0)
                    interaction_action_sum[interaction_index] += action_values[row]
                    interaction_count[interaction_index] += 1.0
                    interaction_control_sum[interaction_index] += control_values[row]
                    interaction_correct_sum[interaction_index] += (
                        losses["control_correct"][row] * semantic_mask[row]
                    )
                    interaction_semantic_count[interaction_index] += semantic_mask[row]
                duration_loss_sum += (losses["motion_duration_loss"] * active).sum()
                duration_mae_sum += (losses["motion_duration_mae_seconds"] * active).sum()
                duration_count += (losses["motion_duration_target_mask"] * active).sum()
                instruction_loss_sum += (losses["latest_instruction_loss"] * active).sum()
                instruction_token_correct += (
                    losses["latest_instruction_token_correct"] * active
                ).sum()
                instruction_token_count += (losses["latest_instruction_token_count"] * active).sum()
                instruction_target_count += (
                    losses["latest_instruction_target_mask"] * active
                ).sum()
                memory_loss_sum += (losses["instruction_memory_loss"] * active).sum()
                memory_token_correct += (losses["instruction_memory_token_correct"] * active).sum()
                memory_token_count += (losses["instruction_memory_token_count"] * active).sum()
                memory_target_count += (losses["instruction_memory_target_mask"] * active).sum()
            for row, (source, semantic_steps, predictions) in enumerate(
                zip(sources, semantic_step_lists, source_control_predictions)
            ):
                if predictions:
                    event_values = _control_event_eval_sums(
                        source,
                        semantic_steps,
                        torch.stack(predictions),
                        motion_fps=MOTION_FPS,
                        action_exec_horizon=int(model.action_exec_horizon),
                    )
                    control_event_sums += torch.tensor(
                        [
                            event_values["stop_idle_latency_seconds_sum"],
                            event_values["stop_idle_latency_count"],
                            event_values["stop_idle_persistence_seconds_sum"],
                            event_values["stop_idle_persistence_count"],
                            event_values["stop_false_motion_reactivation_sum"],
                            event_values["stop_false_motion_reactivation_count"],
                            event_values["interruption_listen_latency_seconds_sum"],
                            event_values["interruption_listen_latency_count"],
                            event_values["interruption_direct_transition_sum"],
                            event_values["interruption_direct_transition_count"],
                            event_values["backchannel_motion_decision_sum"],
                            event_values["backchannel_motion_decision_count"],
                            event_values["backchannel_false_interruption_sum"],
                            event_values["backchannel_false_interruption_count"],
                            event_values["pause_premature_motion_sum"],
                            event_values["pause_premature_motion_count"],
                            event_values["pause_motion_timing_error_seconds_sum"],
                            event_values["pause_motion_timing_error_count"],
                            event_values["hesitation_premature_motion_sum"],
                            event_values["hesitation_premature_motion_count"],
                            event_values["hesitation_final_over_provisional_sum"],
                            event_values["hesitation_final_over_provisional_count"],
                        ],
                        device=self.device,
                    )
                source_semantic_count = len(semantic_steps)
                expected_cache_length = (
                    min(source_semantic_count, max_cache_tokens)
                    if max_cache_tokens > 0
                    else source_semantic_count
                )
                if cache.sequence_lengths[row] != expected_cache_length:
                    raise RuntimeError(
                        f"Validation cache boundary failed for {source_ids[row]}: actual={cache.sequence_lengths[row]} expected={expected_cache_length}"
                    )
                window_count += source_semantic_count
                semantic_count += source_semantic_count
            del cache
            model._latest_reusable_condition = None
            evaluated_sources += len(sources)
        if window_count == 0:
            return None
        packed = torch.stack(
            [
                action_sum,
                control_sum,
                joint_velocity_sum,
                joint_acceleration_sum,
                root_continuity_sum,
                stationary_root_height_sum,
                accuracy_sum,
                torch.tensor(float(window_count), device=self.device),
                torch.tensor(float(semantic_count), device=self.device),
                *phase_action_sum.unbind(),
                *phase_count.unbind(),
                duration_loss_sum,
                duration_mae_sum,
                duration_count,
                instruction_loss_sum,
                instruction_token_correct,
                instruction_token_count,
                instruction_target_count,
                *interaction_action_sum.unbind(),
                *interaction_count.unbind(),
                *interaction_control_sum.unbind(),
                *interaction_correct_sum.unbind(),
                *interaction_semantic_count.unbind(),
                stop_enter_loss_sum,
                stop_stay_loss_sum,
                stop_event_count,
                stop_release_loss_sum,
                stop_release_event_count,
                memory_loss_sum,
                memory_token_correct,
                memory_token_count,
                memory_target_count,
            ]
        )
        gathered = self.accelerator.gather(packed).reshape(-1, 66).sum(dim=0)
        gathered_control_events = (
            self.accelerator.gather(control_event_sums).reshape(-1, 22).sum(dim=0)
        )
        denominator = gathered[7].clamp_min(1.0)
        semantic_denominator = gathered[8].clamp_min(1.0)
        smooth_weighted = (
            joint_velocity_weight * gathered[2]
            + joint_acceleration_weight * gathered[3]
            + root_continuity_weight * gathered[4]
        ) / denominator
        duration_denominator = gathered[17].clamp_min(1.0)
        duration_mean = gathered[15] / duration_denominator
        instruction_denominator = gathered[20].clamp_min(1.0)
        instruction_mean = gathered[18] / instruction_denominator
        memory_denominator = gathered[64].clamp_min(1.0)
        memory_mean = gathered[62] / memory_denominator
        stop_denominator = gathered[59].clamp_min(1.0)
        stop_enter_mean = gathered[57] / stop_denominator
        stop_stay_mean = gathered[58] / stop_denominator
        stop_release_denominator = gathered[61].clamp_min(1.0)
        stop_release_mean = gathered[60] / stop_release_denominator
        total = (
            gathered[0] / denominator
            + float(self.train_cfg.control_loss_weight) * gathered[1] / semantic_denominator
            + smooth_weighted
            + stationary_root_height_weight * gathered[5] / denominator
            + motion_duration_weight * duration_mean
            + latest_instruction_weight * instruction_mean
            + instruction_memory_weight * memory_mean
            + stop_enter_weight * stop_enter_mean
            + stop_stay_weight * stop_stay_mean
            + stop_release_weight * stop_release_mean
        )
        if int(getattr(self.train_cfg, "stage", 0)) == 2:
            total = (
                gathered[0] / denominator
                + smooth_weighted
                + stationary_root_height_weight * gathered[5] / denominator
                + motion_duration_weight * duration_mean
            )
        metrics = {
            "loss": float(total.item()),
            "loss_action": float((gathered[0] / denominator).item()),
            "loss_control": float((gathered[1] / semantic_denominator).item()),
            "loss_smooth_joint_velocity": float((gathered[2] / denominator).item()),
            "loss_smooth_joint_acceleration": float((gathered[3] / denominator).item()),
            "loss_smooth_root_continuity": float((gathered[4] / denominator).item()),
            "loss_smooth_weighted": float(smooth_weighted.item()),
            "loss_stationary_root_height": float((gathered[5] / denominator).item()),
            "loss_stop_enter": float(stop_enter_mean.item()),
            "loss_stop_stay": float(stop_stay_mean.item()),
            "loss_stop_release": float(stop_release_mean.item()),
            "control_accuracy": float((gathered[6] / semantic_denominator).item()),
        }
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        local_evaluation_wall = time.perf_counter() - evaluation_started
        local_timing = torch.tensor(
            [
                local_evaluation_wall,
                evaluation_data_wait,
                max(local_evaluation_wall - evaluation_data_wait, 0.0),
                float(evaluated_sources),
            ],
            device=self.device,
            dtype=torch.float64,
        )
        gathered_timing = self.accelerator.gather(local_timing).reshape(-1, 4)
        evaluation_wall = float(gathered_timing[:, 0].max().item())
        evaluation_data_wait = float(gathered_timing[:, 1].max().item())
        evaluation_model_wall = float(gathered_timing[:, 2].max().item())
        evaluation_sources = float(gathered_timing[:, 3].sum().item())
        if cpu_prefetch is not None:
            cpu_prefetch.close()
        metrics.update(
            {
                "cpu_prefetch_sources_ready": float(prefetch_status.get("sources_ready", 0)),
                "cpu_prefetch_bytes_ready": float(prefetch_status.get("bytes_ready", 0)),
                "cpu_prefetch_complete": float(prefetch_status.get("complete", False)),
                "wall_seconds": float(evaluation_wall),
                "data_wait_seconds": float(evaluation_data_wait),
                "model_wall_seconds": float(evaluation_model_wall),
                "sources_per_second": float(evaluation_sources / max(evaluation_wall, 1e-09)),
            }
        )
        for phase_name, phase_index in (("listen", 0), ("motion", 1), ("idle", 2)):
            phase_denominator = gathered[12 + phase_index]
            if float(phase_denominator.item()) > 0.0:
                metrics[f"loss_action_{phase_name}"] = float(
                    (gathered[9 + phase_index] / phase_denominator).item()
                )
        if float(gathered[17].item()) > 0.0:
            metrics["loss_motion_duration"] = float(duration_mean.item())
            metrics["motion_duration_mae_seconds"] = float((gathered[16] / gathered[17]).item())
            metrics["motion_duration_target_samples"] = float(gathered[17].item())
        if float(gathered[21].item()) > 0.0:
            metrics["loss_latest_instruction"] = float(instruction_mean.item())
            metrics["latest_instruction_token_accuracy"] = float(
                (gathered[19] / gathered[20].clamp_min(1.0)).item()
            )
            metrics["latest_instruction_target_samples"] = float(gathered[21].item())
        if float(gathered[65].item()) > 0.0:
            metrics["loss_instruction_memory"] = float(memory_mean.item())
            metrics["instruction_memory_token_accuracy"] = float(
                (gathered[63] / memory_denominator).item()
            )
            metrics["instruction_memory_target_samples"] = float(gathered[65].item())
        for mode_name, mode_index in (
            ("turn_taking", 0),
            ("interruption", 1),
            ("emergency_stop", 2),
            ("safe_hold", 3),
            ("backchannel", 4),
            ("hesitation", 5),
            ("pause", 6),
        ):
            mode_denominator = gathered[29 + mode_index]
            if float(mode_denominator.item()) > 0.0:
                metrics[f"loss_action_{mode_name}"] = float(
                    (gathered[22 + mode_index] / mode_denominator).item()
                )
            mode_semantic = gathered[50 + mode_index]
            if float(mode_semantic.item()) > 0.0:
                metrics[f"loss_control_{mode_name}"] = float(
                    (gathered[36 + mode_index] / mode_semantic).item()
                )
                metrics[f"control_accuracy_{mode_name}"] = float(
                    (gathered[43 + mode_index] / mode_semantic).item()
                )
        if float(gathered_control_events[1].item()) > 0.0:
            metrics["stop_idle_latency_seconds"] = float(
                (gathered_control_events[0] / gathered_control_events[1]).item()
            )
        if float(gathered_control_events[3].item()) > 0.0:
            metrics["stop_idle_persistence_seconds"] = float(
                (gathered_control_events[2] / gathered_control_events[3]).item()
            )
        if float(gathered_control_events[5].item()) > 0.0:
            metrics["stop_false_motion_reactivation_rate"] = float(
                (gathered_control_events[4] / gathered_control_events[5]).item()
            )
        if float(gathered_control_events[7].item()) > 0.0:
            metrics["interruption_listen_latency_seconds"] = float(
                (gathered_control_events[6] / gathered_control_events[7]).item()
            )
        if float(gathered_control_events[9].item()) > 0.0:
            metrics["interruption_direct_transition_rate"] = float(
                (gathered_control_events[8] / gathered_control_events[9]).item()
            )
        if float(gathered_control_events[11].item()) > 0.0:
            metrics["backchannel_motion_preservation_rate"] = float(
                (gathered_control_events[10] / gathered_control_events[11]).item()
            )
        if float(gathered_control_events[13].item()) > 0.0:
            metrics["backchannel_false_interruption_rate"] = float(
                (gathered_control_events[12] / gathered_control_events[13]).item()
            )
        if float(gathered_control_events[15].item()) > 0.0:
            metrics["pause_premature_motion_rate"] = float(
                (gathered_control_events[14] / gathered_control_events[15]).item()
            )
        if float(gathered_control_events[17].item()) > 0.0:
            metrics["pause_motion_timing_mae_seconds"] = float(
                (gathered_control_events[16] / gathered_control_events[17]).item()
            )
        if float(gathered_control_events[19].item()) > 0.0:
            metrics["hesitation_premature_motion_rate"] = float(
                (gathered_control_events[18] / gathered_control_events[19]).item()
            )
        if float(gathered_control_events[21].item()) > 0.0:
            metrics["hesitation_final_over_provisional_accuracy"] = float(
                (gathered_control_events[20] / gathered_control_events[21]).item()
            )
        if int(getattr(self.train_cfg, "stage", 0)) == 1:
            metrics = {
                k: v
                for (k, v) in metrics.items()
                if not k.startswith(
                    (
                        "loss_action",
                        "loss_smooth",
                        "loss_stationary_root_height",
                        "loss_motion_duration",
                        "motion_duration_",
                    )
                )
            }
        if getattr(self, "_speech_val_dataset", None) is not None:
            from movens_live.training.speech_validation import evaluate_speech_semantics

            metrics.update(
                evaluate_speech_semantics(
                    model, self._speech_val_dataset, self.accelerator, launch_config=self.cfg
                )
            )
        return metrics
