from movens_live.config import transform as pt
from movens_live.config.config import LaunchConfig, TrainConfig
from movens_live.config.data import SessionDataConfig
from movens_live.config.model import MovensModelConfig
from movens_live.config.transform import DataTransform


class TrainingConfig(TrainConfig):
    motion_only: bool = False
    initial_checkpoint: str | None = None
    speech_generated_history_probability: float = 0.0
    speech_generated_history_warmup_steps: int = 12500
    speech_generated_history_ramp_steps: int = 37500
    speech_reply_loss_weight: float = 0.0
    speech_qa_loss_weight: float = 0.0
    speech_qa_learning_rate: float = 5e-05
    speech_qa_warmup_updates: int = 40
    speech_reply_positive_weight: float = 8.0
    stage: int = 0
    stage1_checkpoint: str | None = None
    stage2_source_batch_size: int = 16
    stage2_motion_fraction: float = 0.7
    stage2_transition_fraction: float = 0.2
    stage2_sampling_policy: str = "single_pass"
    stage2_data_prefetch: bool = True
    full_duplex_semantics_version: int = 9
    control_loss_weight: float = 1.0
    control_head_lr_multiplier: float = 1.0
    joint_velocity_loss_weight: float = 0.0
    joint_acceleration_loss_weight: float = 0.0
    root_continuity_loss_weight: float = 0.0
    stationary_root_height_loss_weight: float = 0.0
    motion_duration_loss_weight: float = 0.0
    latest_instruction_loss_weight: float = 0.0
    instruction_memory_loss_weight: float = 0.0
    stop_enter_loss_weight: float = 0.0
    stop_stay_loss_weight: float = 0.0
    stop_release_loss_weight: float = 0.0
    tbptt_unroll_steps: int = 0
    full_source_gradient_checkpointing: bool = False
    qwen_kv_gradient_horizon_windows: int = 1
    dense_window_accumulation_steps: int = 1
    source_accumulation_groups: int = 1
    target_effective_sources_per_gpu: int = 16
    source_length_lookahead_batches: int = 4
    dynamic_source_refill: bool = True
    dynamic_source_context_reserve_tokens: int = 128
    compact_inactive_action_rows: bool = True


class DynamicDataTransform(DataTransform):
    repack: pt.SeedPosttrainRepackTransform
    field: pt.ActionStateTransform
    model: pt.MotionModelTransform


class DynamicDataConfig(SessionDataConfig):
    transform: DynamicDataTransform


class DynamicLaunchConfig(LaunchConfig):
    train: TrainingConfig
    data: DynamicDataConfig
    model: MovensModelConfig
