from __future__ import annotations
import json
from typing import Any, List, Optional
import numpy as np
import torch
from pydantic import BaseModel, Field
from torchvision.transforms import v2
from movens_live.config.augmentation import *
from movens_live.data.motion_repr import build_seed_textop_action, build_seed_textop_state
from movens_live.utils import resolve_path, pad_to_len

IGNORE_INDEX = -100


class RepackTransform(BaseModel):
    def __call__(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        return data


class ModelTransform(BaseModel):
    def __call__(self, data: dict[str, Any], no_aug: bool = False, **kwargs) -> dict[str, Any]:
        return data


class FieldTransform(BaseModel):
    def __call__(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        return data


class DataTransform(BaseModel):
    repack: RepackTransform
    model: ModelTransform
    field: FieldTransform

    def __call__(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        data = self.repack(data, **kwargs)
        data = self.field(data, **kwargs)
        data = self.model(data, **kwargs)
        return data


class ActionStateTransform(FieldTransform):
    stat_path: str
    action_norm_type: str = "bounds"
    stat_action_key: str = "action"
    stat_state_key: str = "states"
    use_norm_mask: bool = False
    action_norm_masks: List[bool] = [True, True, True, True, True, True, False]
    action_min: Optional[List[float]] = None
    action_max: Optional[List[float]] = None
    state_min: Optional[List[float]] = None
    state_max: Optional[List[float]] = None
    normalize_state: bool = False
    pad_action_dim: int | None = None
    pad_state_dim: int | None = None

    def model_post_init(self, __context: Any) -> None:
        if not self.stat_path:
            return
        with open(resolve_path(self.stat_path), "r") as f:
            stats = json.load(f)
            self.populate_stats(stats)

    def populate_stats(self, stats: dict[str, Any]):
        if self.action_norm_type == "bounds_q99":
            self.action_min = stats[self.stat_action_key]["q01"]
            self.action_max = stats[self.stat_action_key]["q99"]
            if self.normalize_state:
                self.state_min = stats[self.stat_state_key]["q01"]
                self.state_max = stats[self.stat_state_key]["q99"]
        elif self.action_norm_type == "bounds":
            self.action_min = stats[self.stat_action_key]["min"]
            self.action_max = stats[self.stat_action_key]["max"]
            if self.normalize_state:
                self.state_min = stats[self.stat_state_key]["min"]
                self.state_max = stats[self.stat_state_key]["max"]
        else:
            raise ValueError(f"Unsupported action normalization type: {self.action_norm_type}")
        if self.pad_action_dim is not None:
            self.action_min = pad_to_len(
                np.array(self.action_min, dtype=np.float32), self.pad_action_dim, dim=0
            )[0].tolist()
            self.action_max = pad_to_len(
                np.array(self.action_max, dtype=np.float32), self.pad_action_dim, dim=0
            )[0].tolist()
        if self.pad_state_dim is not None and self.normalize_state:
            self.state_min = pad_to_len(
                np.array(self.state_min, dtype=np.float32), self.pad_state_dim, dim=0
            )[0].tolist()
            self.state_max = pad_to_len(
                np.array(self.state_max, dtype=np.float32), self.pad_state_dim, dim=0
            )[0].tolist()

    def __call__(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        assert self.action_min is not None and self.action_max is not None, (
            f"{self.stat_path} is not loaded properly. Probably {resolve_path(self.stat_path)} does not exist."
        )
        action_min = np.array(self.action_min, dtype=np.float32)
        action_max = np.array(self.action_max, dtype=np.float32)
        if self.normalize_state:
            data["states"] = self.normalize_state_func(data["states"])
        ill_mask = np.abs(action_max - action_min) < 0.0001 * (
            np.abs(action_max) + np.abs(action_min) + 1e-08
        )
        action_max[ill_mask] = 1.0
        actions_normalized = np.where(
            ill_mask,
            data["actions"],
            (data["actions"] - action_min) / (action_max - action_min) * 2 - 1,
        )
        if self.use_norm_mask:
            actions = np.where(self.action_norm_masks, actions_normalized, data["actions"])
        else:
            actions = actions_normalized
        if "smoothness_context_actions" in data:
            context_actions = np.asarray(data["smoothness_context_actions"], dtype=np.float32)
            context_normalized = np.where(
                ill_mask,
                context_actions,
                (context_actions - action_min) / (action_max - action_min) * 2 - 1,
            )
            if self.use_norm_mask:
                normalized_context = np.where(
                    self.action_norm_masks, context_normalized, context_actions
                )
            else:
                normalized_context = context_normalized
            data["raw_smoothness_context_actions"] = context_actions
            data["smoothness_context_actions"] = np.clip(normalized_context, -1, 1).astype(
                np.float32
            )
        actions = np.clip(actions, -1, 1).astype(np.float32)
        data["raw_actions"] = data["actions"]
        data["actions"] = actions
        return data

    def normalize(self, action, **kwargs):
        data = {"actions": action}
        return self.__call__(data)["actions"]

    def normalize_state_func(self, states, **kwargs):
        state_min = np.array(self.state_min, dtype=np.float32)
        state_max = np.array(self.state_max, dtype=np.float32)
        ill_mask = np.abs(state_max - state_min) < 0.0001 * (
            np.abs(state_max) + np.abs(state_min) + 1e-08
        )
        state_max[ill_mask] = 1.0
        current_state = np.where(
            ill_mask, 0, (states - state_min) / (state_max - state_min) * 2 - 1
        )
        current_state = np.clip(current_state, -1, 1).astype(np.float32)
        if np.isnan(current_state).any():
            current_state = np.nan_to_num(current_state, nan=0.0)
        return current_state

    def reverse_call(self, array: Any, **kwargs) -> Any:
        assert self.action_min is not None and self.action_max is not None
        action_min = np.array(self.action_min)
        action_max = np.array(self.action_max)
        reversed_array = (array + 1) / 2 * (action_max - action_min) + action_min
        return reversed_array

    def denormalize_L1_action_err(self, L1_err):
        array_class = torch.tensor if torch.is_tensor(L1_err) else np.array
        where = torch.where if torch.is_tensor(L1_err) else np.where
        data_type = L1_err.dtype
        if self.action_norm_type == "bounds" or self.action_norm_type == "bounds_q99":
            low = array_class(self.action_min, dtype=data_type)
            high = array_class(self.action_max, dtype=data_type)
            if self.use_norm_mask:
                if torch.is_tensor(L1_err):
                    low = low.to(L1_err.device)
                    high = high.to(L1_err.device)
                    action_norm_masks = torch.tensor(self.action_norm_masks, device=L1_err.device)
                else:
                    action_norm_masks = self.action_norm_masks
                result = where(action_norm_masks, 0.5 * L1_err * (high - low), L1_err)
            else:
                result = 0.5 * L1_err * (high - low)
            return result
        else:
            raise NotImplementedError

    def denormalize(self, normalized: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        array_class = torch.tensor if torch.is_tensor(normalized) else np.array
        where = torch.where if torch.is_tensor(normalized) else np.where
        data_type = normalized.dtype
        if self.action_norm_type == "bounds" or self.action_norm_type == "bounds_q99":
            if self.action_norm_type == "bounds":
                low = array_class(self.action_min, dtype=data_type)
                high = array_class(self.action_max, dtype=data_type)
            elif self.action_norm_type == "bounds_q99":
                low = array_class(self.action_min, dtype=data_type)
                high = array_class(self.action_max, dtype=data_type)
            if not self.use_norm_mask:
                assert self.action_min is not None
                action_norm_masks = [True] * len(self.action_min)
            else:
                action_norm_masks = self.action_norm_masks
            if torch.is_tensor(normalized):
                low = low.to(normalized.device)
                high = high.to(normalized.device)
                action_norm_masks = torch.tensor(action_norm_masks, device=normalized.device)
            else:
                action_norm_masks = np.array(action_norm_masks)
            action = where(
                action_norm_masks, 0.5 * (normalized + 1) * (high - low) + low, normalized
            )
        return action


class SeedPosttrainRepackTransform(ModelTransform):
    dataset_name: str = "seed-g1"
    action_chunk_size: int = 16
    rtc_prefix_frames: int = 0
    use_delta_actions: bool = False
    textop_actions: bool = False
    root40_actions: bool = False
    root_delta_actions: bool = False
    num_past_frames: int = 0
    pad_action_dim: int | None = None
    pad_state_dim: int | None = None

    def __call__(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        actions = np.asarray(data["actions"], dtype=np.float32)
        action_mask = np.asarray(
            data.get("action_mask", np.ones(actions.shape[0], dtype=np.float32)), dtype=np.float32
        )
        states = data.get("states", np.zeros((1, actions.shape[1]), dtype=np.float32))
        states = np.asarray(states, dtype=np.float32)
        if states.ndim == 1:
            states = states[None, :]
        action_reference_states = data.get("action_reference_states", states)
        action_reference_states = np.asarray(action_reference_states, dtype=np.float32)
        if action_reference_states.ndim == 1:
            action_reference_states = action_reference_states[None, :]
        smoothness_context_actions = data.get("smoothness_context_actions")
        smoothness_context_reference_states = data.get("smoothness_context_reference_states")
        if (smoothness_context_actions is None) != (smoothness_context_reference_states is None):
            raise ValueError(
                "Temporal smoothness context actions/reference must be provided together"
            )
        if smoothness_context_actions is not None:
            smoothness_context_actions = np.asarray(smoothness_context_actions, dtype=np.float32)
            smoothness_context_reference_states = np.asarray(
                smoothness_context_reference_states, dtype=np.float32
            )
            if smoothness_context_actions.ndim == 1:
                smoothness_context_actions = smoothness_context_actions[None, :]
            if smoothness_context_reference_states.ndim == 1:
                smoothness_context_reference_states = smoothness_context_reference_states[None, :]
        if self.root40_actions and (not self.textop_actions):
            raise ValueError("root40_actions requires the SEED textop action pipeline")
        enabled_action_modes = (
            int(self.textop_actions) + int(self.use_delta_actions) + int(self.root_delta_actions)
        )
        if enabled_action_modes > 1:
            raise ValueError(
                "Only one of textop_actions/use_delta_actions/root_delta_actions can be enabled"
            )
        if self.textop_actions:
            if (
                actions.shape[1] < 36
                or states.shape[1] < 36
                or action_reference_states.shape[1] < 36
            ):
                raise ValueError("textop_actions requires 36D SEED action/state/reference")
            if self.root40_actions:
                from movens_live.data.motion_repr40 import (
                    build_root40_action,
                    build_root40_state,
                    choose_heading_anchor,
                )

                anchor = choose_heading_anchor(states[:, :36])
                actions = build_root40_action(
                    actions[:, :36], action_reference_states[:, :36], anchor
                )
                states = build_root40_state(states[:, :36], anchor)
            else:
                actions = build_seed_textop_action(actions[:, :36], action_reference_states[:, :36])
                states = build_seed_textop_state(states[:, :36])
            if smoothness_context_actions is not None:
                if smoothness_context_actions.shape != (
                    2,
                    36,
                ) or smoothness_context_reference_states.shape != (1, 36):
                    raise ValueError(
                        f"TextOp temporal context requires two 36D actions and one 36D reference state, got actions={smoothness_context_actions.shape} reference={smoothness_context_reference_states.shape}"
                    )
                if self.root40_actions:
                    smoothness_context_actions = build_root40_action(
                        smoothness_context_actions, smoothness_context_reference_states, anchor
                    )
                else:
                    smoothness_context_actions = build_seed_textop_action(
                        smoothness_context_actions, smoothness_context_reference_states
                    )
            if action_mask.ndim == 1:
                frame_mask = action_mask
            elif action_mask.ndim == 2:
                if action_mask.shape[0] != actions.shape[0]:
                    raise ValueError(
                        f"TextOp action mask length does not match actions: mask={action_mask.shape}, actions={actions.shape}"
                    )
                frame_mask = (action_mask > 0).any(axis=1).astype(np.float32)
            else:
                raise ValueError(f"TextOp action mask must be 1D or 2D, got {action_mask.shape}")
            action_mask = np.repeat(frame_mask[:, None], actions.shape[1], axis=1)
        elif self.use_delta_actions:
            if actions.shape[0] < 2:
                raise ValueError(
                    "SeedPosttrainRepackTransform requires at least 2 action steps for delta mode"
                )
            actions = actions[1:] - actions[:-1]
            action_mask = action_mask[1:]
            if "future_progress" in data:
                data = dict(data)
                data["future_progress"] = np.asarray(data["future_progress"], dtype=np.float32)[1:]
        elif self.root_delta_actions:
            if actions.shape[1] < 36 or states.shape[1] < 36:
                raise ValueError("root_delta_actions requires 36D SEED action/state")
            prev_root = np.concatenate([states[-1:, 29:36], actions[:-1, 29:36]], axis=0)
            actions = actions.copy()
            actions[:, 29:36] = actions[:, 29:36] - prev_root
        if action_mask.ndim == 1:
            action_mask = np.repeat(action_mask[:, None], actions.shape[1], axis=1)
        states, _ = (
            pad_to_len(states, self.pad_state_dim)
            if self.pad_state_dim is not None
            else (states, None)
        )
        if self.pad_action_dim is not None:
            actions, _ = pad_to_len(actions, self.pad_action_dim)
            action_mask, _ = pad_to_len(action_mask, self.pad_action_dim)
            if smoothness_context_actions is not None:
                smoothness_context_actions, _ = pad_to_len(
                    smoothness_context_actions, self.pad_action_dim
                )
        instruction = str(data.get("instruction", "")).strip()
        output = {
            "states": states.astype(np.float32),
            "actions": actions.astype(np.float32),
            "instruction": instruction,
            "dataset": data.get("dataset_name", self.dataset_name),
            "actions_mask": action_mask.astype(np.float32),
        }
        if "progress" in data:
            output["progress"] = np.asarray(data["progress"], dtype=np.float32)
        if "future_progress" in data:
            output["future_progress"] = np.asarray(data["future_progress"], dtype=np.float32)
        if smoothness_context_actions is not None:
            output["smoothness_context_actions"] = np.asarray(
                smoothness_context_actions, dtype=np.float32
            )
        for key in (
            "row_id",
            "step_index",
            "move_name",
            "motion_name",
            "motion_dir",
            "frame_id",
            "audio",
            "audio_waveform",
            "audio_sampling_rate",
            "audio_path",
            "audio_start_sec",
            "audio_duration_sec",
            "full_audio",
            "video",
            "video_path",
            "video_sample_fps",
            "video_size_pixels",
            "source_video_fps",
            "video_duration_sec",
            "full_video",
            "video_embed_path",
            "pixel_values_videos",
            "video_grid_thw",
            "video_second_per_grid",
            "vlm_hidden_states",
            "omni_hidden_path",
            "total_frames",
        ):
            if key in data:
                output[key] = data[key]
        return output


class MotionModelTransform(ModelTransform):
    resize: ResizeImage = Field(default_factory=lambda: ResizeImage(size=224))
    center_crop: CenterCrop = Field(default_factory=lambda: CenterCrop(size=224))
    color_jitter: ColorJitter = Field(default_factory=lambda: ColorJitter())
    gaussian_noise: GaussianNoise = Field(
        default_factory=lambda: GaussianNoise(mean=0, std=3, prob_skip=0.1)
    )
    img_aug: bool = False
    text_only: bool = False
    audio_only: bool = False
    video_only: bool = False
    video_size_pixels: int = 50176
    adaptive_resize: bool = False
    img_sizes: dict[str, Any] = Field(
        default_factory=lambda: {"egodex": [270, 480], "he": [240, 320]}
    )

    def __call__(
        self, data: dict[str, Any], vlm_processor=None, no_aug=False, **kwargs
    ) -> dict[str, Any]:
        if self.audio_only and "audio_waveform" in data:
            if vlm_processor is None:
                raise ValueError("Movens-Live online audio requires the Qwen2.5-Omni processor")
            from movens_live.data.qwen_streaming_audio import prepare_qwen_streaming_audio_window

            inputs = prepare_qwen_streaming_audio_window(
                vlm_processor,
                data["audio_waveform"],
                first_window=int(data.get("step_index", 0)) == 0,
                sampling_rate=int(data.get("audio_sampling_rate", 16000)),
            )
            inputs["dataset_name"] = data.get("dataset", data.get("dataset_name", "unknown"))
            inputs["raw_actions"] = data["raw_actions"]
            if "actions_mask" in data:
                inputs["actions_mask"] = data["actions_mask"]
            inputs["actions"] = data["actions"]
            inputs["states"] = data["states"]
            inputs["instruction"] = str(data.get("instruction", ""))
            if "progress" in data:
                inputs["progress"] = data["progress"]
            if "future_progress" in data:
                inputs["future_progress"] = data["future_progress"]
            if "smoothness_context_actions" in data:
                inputs["smoothness_context_actions"] = data["smoothness_context_actions"]
            return inputs
        if "vlm_hidden_states" in data:
            instruction = str(data.get("instruction", ""))
            hidden_states = torch.as_tensor(data["vlm_hidden_states"])
            inputs = {
                "input_ids": torch.ones((hidden_states.shape[0],), dtype=torch.long),
                "attention_mask": torch.ones((hidden_states.shape[0],), dtype=torch.long),
                "vlm_hidden_states": hidden_states,
            }
            inputs["dataset_name"] = data.get("dataset", data.get("dataset_name", "unknown"))
            inputs["raw_actions"] = data["raw_actions"]
            if "actions_mask" in data:
                inputs["actions_mask"] = data["actions_mask"]
            inputs["actions"] = data["actions"]
            inputs["states"] = data["states"]
            inputs["instruction"] = instruction
            if "progress" in data:
                inputs["progress"] = data["progress"]
            if "future_progress" in data:
                inputs["future_progress"] = data["future_progress"]
            if "smoothness_context_actions" in data:
                inputs["smoothness_context_actions"] = data["smoothness_context_actions"]
            for key in (
                "row_id",
                "move_name",
                "motion_name",
                "motion_dir",
                "frame_id",
                "total_frames",
                "audio_path",
                "audio_start_sec",
                "audio_duration_sec",
                "full_audio",
                "video_path",
                "video_sample_fps",
                "video_size_pixels",
                "source_video_fps",
                "video_duration_sec",
                "full_video",
                "video_embed_path",
                "video_clip_start_sec",
                "video_clip_duration_sec",
                "omni_hidden_path",
            ):
                if key in data:
                    inputs[key] = data[key]
            return inputs
        if self.video_only and ("video" in data or "pixel_values_videos" in data):
            instruction = str(data.get("instruction", "")).strip()
            inputs = self.build_qwenvl_inputs(
                vlm_processor,
                imgs=None,
                instruction=instruction,
                video=data.get("video", None),
                video_path=data.get("video_path", "video.mp4"),
                video_size_pixels=data.get("video_size_pixels", self.video_size_pixels),
                video_sample_fps=data.get("video_sample_fps", 1.0),
                pixel_values_videos=data.get("pixel_values_videos", None),
                video_grid_thw=data.get("video_grid_thw", None),
                video_second_per_grid=data.get("video_second_per_grid", None),
            )
            inputs["dataset_name"] = data.get("dataset", "unknown")
            inputs["raw_actions"] = data["raw_actions"]
            if "actions_mask" in data:
                inputs["actions_mask"] = data["actions_mask"]
            inputs["actions"] = data["actions"]
            inputs["states"] = data["states"]
            inputs["instruction"] = instruction
            if "progress" in data:
                inputs["progress"] = data["progress"]
            if "future_progress" in data:
                inputs["future_progress"] = data["future_progress"]
            for key in (
                "row_id",
                "move_name",
                "motion_name",
                "motion_dir",
                "frame_id",
                "total_frames",
                "video_path",
                "video_sample_fps",
                "video_size_pixels",
                "source_video_fps",
                "video_duration_sec",
                "full_video",
                "video_embed_path",
            ):
                if key in data:
                    inputs[key] = data[key]
            return inputs
        if self.audio_only and "vlm_hidden_states" in data:
            instruction = str(data.get("instruction", ""))
            hidden_states = torch.as_tensor(data["vlm_hidden_states"])
            inputs = {
                "input_ids": torch.ones((hidden_states.shape[0],), dtype=torch.long),
                "attention_mask": torch.ones((hidden_states.shape[0],), dtype=torch.long),
                "vlm_hidden_states": hidden_states,
            }
            inputs["dataset_name"] = data.get("dataset", "unknown")
            inputs["raw_actions"] = data["raw_actions"]
            if "actions_mask" in data:
                inputs["actions_mask"] = data["actions_mask"]
            inputs["actions"] = data["actions"]
            inputs["states"] = data["states"]
            inputs["instruction"] = instruction
            if "progress" in data:
                inputs["progress"] = data["progress"]
            if "future_progress" in data:
                inputs["future_progress"] = data["future_progress"]
            for key in (
                "row_id",
                "move_name",
                "motion_name",
                "motion_dir",
                "frame_id",
                "total_frames",
                "audio_path",
                "audio_start_sec",
                "audio_duration_sec",
                "full_audio",
                "omni_hidden_path",
            ):
                if key in data:
                    inputs[key] = data[key]
            return inputs
        if self.audio_only and "audio" in data:
            instruction = str(data.get("instruction", ""))
            inputs = self.build_qwenvl_inputs(
                vlm_processor,
                imgs=None,
                instruction=instruction,
                audio=data["audio"],
                audio_path=data.get("audio_path", "audio.wav"),
            )
            inputs["dataset_name"] = data.get("dataset", "unknown")
            inputs["raw_actions"] = data["raw_actions"]
            if "actions_mask" in data:
                inputs["actions_mask"] = data["actions_mask"]
            inputs["actions"] = data["actions"]
            inputs["states"] = data["states"]
            inputs["instruction"] = instruction
            if "progress" in data:
                inputs["progress"] = data["progress"]
            if "future_progress" in data:
                inputs["future_progress"] = data["future_progress"]
            for key in (
                "row_id",
                "move_name",
                "motion_name",
                "motion_dir",
                "frame_id",
                "total_frames",
                "audio_path",
                "audio_start_sec",
                "audio_duration_sec",
                "full_audio",
            ):
                if key in data:
                    inputs[key] = data[key]
            return inputs
        if self.text_only:
            instruction = data["instruction"]
            inputs = self.build_qwenvl_inputs(vlm_processor, imgs=None, instruction=instruction)
            inputs["dataset_name"] = data.get("dataset", "unknown")
            inputs["raw_actions"] = data["raw_actions"]
            if "actions_mask" in data:
                inputs["actions_mask"] = data["actions_mask"]
            inputs["actions"] = data["actions"]
            inputs["states"] = data["states"]
            inputs["instruction"] = instruction
            if "progress" in data:
                inputs["progress"] = data["progress"]
            if "future_progress" in data:
                inputs["future_progress"] = data["future_progress"]
            for key in ("row_id", "move_name", "motion_dir", "frame_id", "total_frames"):
                if key in data:
                    inputs[key] = data[key]
            return inputs
        do_img_aug = False if no_aug else self.img_aug
        if self.adaptive_resize:
            assert data["dataset"] is not None
            match data["dataset"]:
                case "egodex":
                    target_size = self.img_sizes["egodex"]
                case "humanoid-everyday":
                    target_size = self.img_sizes["he"]
                case _:
                    target_size = (256, 256)
            resizer = ResizeImage(size=tuple(target_size))()
            center_crop = CenterCrop(size=tuple(target_size))()
        else:
            resizer = self.resize()
            center_crop = self.center_crop()
        t1 = v2.Compose(
            [resizer, center_crop, self.color_jitter() if do_img_aug else v2.Identity()]
        )
        images = [t1(img) for img in data["observations"]]
        instruction = data["instruction"]
        inputs: dict = self.build_qwenvl_inputs(vlm_processor, images, instruction)
        inputs["dataset_name"] = data.get("dataset", "unknown")
        inputs["raw_actions"] = data["raw_actions"]
        if "actions_mask" in data:
            inputs["actions_mask"] = data["actions_mask"]
        inputs["raw_images"] = images
        inputs["actions"] = data["actions"]
        inputs["states"] = data["states"]
        inputs["instruction"] = data["instruction"]
        if "progress" in data:
            inputs["progress"] = data["progress"]
        if "future_progress" in data:
            inputs["future_progress"] = data["future_progress"]
        for key in ("row_id", "move_name", "motion_dir", "frame_id", "total_frames"):
            if key in data:
                inputs[key] = data[key]
        return inputs

    def build_qwenvl_inputs(
        self,
        vlm_processor,
        imgs,
        instruction,
        audio=None,
        audio_path=None,
        video=None,
        video_path=None,
        video_size_pixels=None,
        video_sample_fps=1.0,
        pixel_values_videos=None,
        video_grid_thw=None,
        video_second_per_grid=None,
        **kwargs,
    ) -> tuple[dict, int]:
        omni_default_system = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."
        if audio is not None:
            content = [{"type": "audio", "audio": str(audio_path or "audio.wav")}]
            if str(instruction).strip():
                content.append({"type": "text", "text": str(instruction).strip()})
            messages = [
                [
                    {"role": "system", "content": [{"type": "text", "text": omni_default_system}]},
                    {"role": "user", "content": content},
                ]
            ]
            texts = [
                vlm_processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                for m in messages
            ]
            inputs = vlm_processor(
                text=texts,
                audio=[np.asarray(audio, dtype=np.float32)],
                padding=True,
                return_tensors="pt",
            )
            return inputs
        if video is not None or pixel_values_videos is not None:
            size_pixels = int(video_size_pixels or self.video_size_pixels)
            content = [{"type": "video", "video": str(video_path or "video.mp4")}]
            if str(instruction).strip():
                content.append({"type": "text", "text": str(instruction).strip()})
            messages = [
                [
                    {"role": "system", "content": [{"type": "text", "text": omni_default_system}]},
                    {"role": "user", "content": content},
                ]
            ]
            texts = [
                vlm_processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                for m in messages
            ]
            if pixel_values_videos is not None and video_grid_thw is not None:
                video_grid_arr = np.asarray(video_grid_thw)
                video_grid_for_text = (
                    video_grid_arr[0] if video_grid_arr.ndim == 2 else video_grid_arr
                )
                if video_second_per_grid is None:
                    second_per_grid = float(
                        vlm_processor.video_processor.temporal_patch_size
                    ) / float(video_sample_fps)
                    video_second_per_grid = np.asarray([second_per_grid], dtype=np.float32)
                texts = vlm_processor.replace_multimodal_special_tokens(
                    texts,
                    iter([]),
                    iter([]),
                    iter([video_grid_for_text]),
                    iter([float(np.asarray(video_second_per_grid).reshape(-1)[0])]),
                    False,
                    25,
                    2.0,
                )
                inputs = vlm_processor.tokenizer(texts, padding=True, return_tensors="pt")
                inputs = {k: v for k, v in inputs.items()}
                inputs["pixel_values_videos"] = torch.as_tensor(
                    pixel_values_videos, dtype=torch.float32
                )
                inputs["video_grid_thw"] = torch.as_tensor(video_grid_thw, dtype=torch.long)
                inputs["video_second_per_grid"] = torch.as_tensor(
                    video_second_per_grid, dtype=torch.float32
                ).reshape(-1)
                return inputs
            return vlm_processor(
                text=texts,
                videos=[np.asarray(video, dtype=np.uint8)],
                padding=True,
                return_tensors="pt",
                use_audio_in_video=False,
                videos_kwargs={
                    "size": {"shortest_edge": size_pixels, "longest_edge": size_pixels},
                    "fps": float(video_sample_fps),
                },
            )
        if imgs is None:
            messages = [
                [
                    {"role": "system", "content": [{"type": "text", "text": omni_default_system}]},
                    {"role": "user", "content": [{"type": "text", "text": instruction}]},
                ]
            ]
            texts = [
                vlm_processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                for m in messages
            ]
            inputs = vlm_processor(text=texts, padding=True, return_tensors="pt")
            return inputs
        from qwen_vl_utils import process_vision_info

        messages = []
        content = [{"type": "image", "image": img} for img in imgs]
        content.append({"type": "text", "text": instruction})
        user_msg = {"role": "user", "content": content}
        system_msg = {"role": "system", "content": [{"type": "text", "text": omni_default_system}]}
        messages.append([system_msg, user_msg])
        texts = [
            vlm_processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in messages
        ]
        image_inputs, video_inputs = process_vision_info(messages, image_patch_size=16)
        inputs = vlm_processor(
            text=texts, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
        )
        return inputs
