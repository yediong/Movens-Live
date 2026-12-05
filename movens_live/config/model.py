from movens_live.config.motion import MotionGeneratorConfig
from pydantic import model_validator
from typing_extensions import Self


class MovensModelConfig(MotionGeneratorConfig):
    action_representation: str = "textop39"
    interaction_architecture: str = "legacy"
    speech_visual_qa_enabled: bool = False
    speech_qa_mode: str = "shared_legacy"
    speech_reply_detach_body: bool = True
    action_mask_aware_positions: bool = False
    action_input_projection_fp32: bool = False
    action_chunk_size: int = 30
    action_exec_horizon: int = 20
    streaming_qwen_enabled: bool = True
    streaming_qwen_trainable_last_layers: int = 2
    streaming_qwen_train_final_norm: bool = True
    control_head_type: str = "mlp"
    instruction_memory_mode: str = "legacy"
    qwen_memory_window_seconds: float = 0.0
    qwen_trainable_master_fp32: bool = False
    streaming_memory_dim: int = 512
    streaming_memory_layers: int = 2
    streaming_memory_heads: int = 8
    streaming_memory_dropout: float = 0.0
    streaming_max_cache_tokens: int = 512
    control_condition_train_mode: str = "hard"
    control_condition_inference_mode: str = "hard"
    control_condition_temperature: float = 1.0
    state_aware_serial_control: bool = False
    predict_motion_duration: bool = False
    motion_duration_default_seconds: float = 8.0
    motion_duration_distribution_bins: int = 1
    motion_duration_min_seconds: float = 0.5
    motion_duration_max_seconds: float = 180.0
    instruction_recency_slots: int = 0
    max_delay: int = 11

    @model_validator(mode="after")
    def validate_full_duplex_rtc_geometry(self) -> Self:
        if self.action_representation not in {"textop39", "root40_v1"}:
            raise ValueError("Unknown action representation")
        if self.action_representation == "root40_v1" and (self.action_dim != 40 or self.odim != 40):
            raise ValueError("root40_v1 requires action_dim=odim=40")
        if self.action_input_projection_fp32 and self.use_dit:
            raise ValueError("FP32 action input projection requires the masked action transformer")
        if self.action_mask_aware_positions and self.use_dit:
            raise ValueError(
                "Mask-aware observation positions require the masked action transformer"
            )
        if self.speech_qa_mode not in {"shared_legacy", "independent_online_lora"}:
            raise ValueError("Unknown speech QA architecture")
        if self.speech_visual_qa_enabled and (not self.streaming_qwen_enabled):
            raise ValueError("speech visual QA requires online streaming Qwen/KV")
        if self.control_head_type not in {"mlp", "token_linear"}:
            raise ValueError("control_head_type must be mlp or token_linear")
        if self.instruction_memory_mode not in {"legacy", "relative_window"}:
            raise ValueError("Unknown instruction_memory_mode")
        if self.qwen_memory_window_seconds < 0:
            raise ValueError("qwen_memory_window_seconds must be non-negative")
        if self.instruction_memory_mode == "relative_window" and (
            self.instruction_recency_slots != 3 or self.qwen_memory_window_seconds <= 0
        ):
            raise ValueError("relative_window requires memory supervision and a positive KV window")
        if self.control_head_type == "token_linear" and self.state_aware_serial_control:
            raise ValueError("token_linear consumes Qwen semantics only")
        if not bool(self.rtc):
            return self
        chunk = int(self.action_chunk_size)
        execute = int(self.action_exec_horizon)
        if not 0 < execute < chunk:
            raise ValueError(
                f"Full-duplex RTC requires 0 < action_exec_horizon < action_chunk_size, got execute={execute}, chunk={chunk}"
            )
        expected_max_delay = chunk - execute + 1
        if int(self.max_delay) != expected_max_delay:
            raise ValueError(
                f"Full-duplex max_delay is the exclusive RTC-prefix bound: expected={expected_max_delay}, got={self.max_delay} for chunk={chunk}, execute={execute}"
            )
        if not float(self.motion_duration_default_seconds) > 0.0:
            raise ValueError("motion_duration_default_seconds must be positive")
        duration_bins = int(self.motion_duration_distribution_bins)
        if duration_bins != 1 and duration_bins < 4:
            raise ValueError("motion_duration_distribution_bins must be 1 or at least 4")
        duration_min = float(self.motion_duration_min_seconds)
        duration_max = float(self.motion_duration_max_seconds)
        if not 0.0 < duration_min < duration_max:
            raise ValueError(
                f"Motion-duration bounds require 0 < min < max, got {duration_min}..{duration_max}"
            )
        if not duration_min <= float(self.motion_duration_default_seconds) <= duration_max:
            raise ValueError(
                "motion_duration_default_seconds must lie inside the configured duration distribution"
            )
        if bool(self.predict_motion_duration) and (not bool(self.streaming_qwen_enabled)):
            raise ValueError("Motion-duration prediction requires the causal Qwen stream")
        if bool(self.state_aware_serial_control) and (not bool(self.streaming_qwen_enabled)):
            raise ValueError("State-aware serial control requires the causal Qwen stream")
        recency_slots = int(self.instruction_recency_slots)
        if recency_slots not in {0, 3}:
            raise ValueError("instruction_recency_slots must be 0 or 3 (latest/previous/first)")
        if recency_slots and (not bool(self.streaming_qwen_enabled)):
            raise ValueError("Instruction recency markers require the causal Qwen stream")
        return self
