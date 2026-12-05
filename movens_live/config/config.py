from __future__ import annotations
import os
from typing_extensions import Self
from pydantic import BaseModel, Field, model_validator
import os
from typing import Any
from pathlib import Path
import datetime
from movens_live.config.transform import DataTransform


class LoggingConfig(BaseModel):
    logging_dir: str = "logs"
    report_to: str | None = None
    log_freq: int = 100


class WandbConfig(BaseModel):
    project: str = "movens_live"
    entity: str | None = None
    group: str | None = None
    id: str | None = None
    name: str | None = None
    resume: str = "allow"

    def model_post_init(self, __context: Any) -> None:
        if self.entity is None:
            self.entity = os.getenv("WANDB_ENTITY", None)


class LossGroupWeightConfig(BaseModel):
    joint_abs: float = 1.0
    root_delta_xy: float = 1.0
    root_rot5_delta: float = 1.0
    root_height: float = 1.0
    foot_contact: float = 1.0
    joint_delta: float = 1.0
    root_delta_local: float = 1.0
    root_rot6d_delta: float = 1.0


class TrainConfig(BaseModel):
    num_workers: int = 8
    val_num_workers: int | None = None
    overfit_single_batch: bool = False
    name: str = "human3d"
    resume_from_checkpoint: str | None = None
    resume_load_full_state: bool = False
    skip_resumed_steps: bool = False
    lora: bool = False
    output_dir: str = ".runs"
    gradient_accumulation_steps: int = 1
    mixed_precision: str = "bf16"
    max_grad_norm: float | None = None
    loss_group_weight: LossGroupWeightConfig = Field(default_factory=LossGroupWeightConfig)
    optimizer_foreach: bool | None = None
    train_batch_size: int = 16
    val_batch_size: int = 16
    val_num_batches: int = 20
    checkpointing_steps: int = 5000
    max_checkpoints_to_keep: int | None = None
    validation_steps: int = 50
    best_checkpoint_min_relative_delta: float = 0.0
    learning_rate: float = 1e-05
    lr_scheduler_type: str = "cosine_with_min_lr"
    lr_scheduler_kwargs: dict[str, float | tuple[float, ...]] = Field(
        default_factory=lambda: {"betas": (0.9, 0.95), "weight_decay": 1e-08, "eps": 1e-08}
    )
    scheduler_specific_kwargs: dict[str, float | tuple[float, ...]] = Field(
        default_factory=lambda: {"min_lr": 5e-07}
    )
    cosine_min_lr_rate: float | None = None
    data_parallel: str = "ddp"
    sharding_strategy: str = "full-shard"
    deepspeed_config: str = ""
    enable_gradient_checkpointing: bool = True
    enable_mixed_precision_training: bool = True
    reduce_in_full_precision: bool = True
    max_training_steps: int | None = 100000
    num_train_epochs: int | None = None
    warmup_steps: int | None = 0
    warmup_ratio: float | None = 0.05

    @model_validator(mode="after")
    def check_warmup(self) -> Self:
        steps, ratio = (self.warmup_steps, self.warmup_ratio)
        if (steps is not None and steps > 0) and (ratio is not None and ratio > 0):
            raise ValueError("Only one of warmup_steps or warmup_ratio can be set")
        steps, ratio = (self.max_training_steps, self.num_train_epochs)
        if (steps is None or steps == 0) and (ratio is None or ratio == 0):
            raise ValueError("At least one of max_training_steps or num_train_epochs must be set")
        if steps is not None and ratio is not None and (steps > 0) and (ratio > 0):
            raise ValueError("Only one of max_training_steps or num_train_epochs can be set")
        if self.cosine_min_lr_rate is not None:
            rate = float(self.cosine_min_lr_rate)
            if not 0.0 <= rate <= 1.0:
                raise ValueError(
                    f"cosine_min_lr_rate must be within [0, 1], got {self.cosine_min_lr_rate}"
                )
            if self.lr_scheduler_type != "cosine_with_min_lr":
                raise ValueError(
                    "cosine_min_lr_rate requires lr_scheduler_type='cosine_with_min_lr'"
                )
        return self

    def model_post_init(self, __context: Any) -> None:
        if self.lr_scheduler_type != "cosine_with_min_lr":
            self.scheduler_specific_kwargs = {}
        if not os.path.isabs(self.deepspeed_config):
            from movens_live.utils import resolve_path

            self.deepspeed_config = os.path.abspath(resolve_path(self.deepspeed_config))


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 21074
    device: str = "cuda:0"
    policy: str | None = None
    action_exec_horizon: int | None = None
    rtc: bool = False
    run_dir: str
    ckpt_step: int | str

    @model_validator(mode="after")
    def set_policy(self):
        if self.policy is None:
            run_dir_path = Path(self.run_dir)
            self.policy = run_dir_path.parts[1]
        return self


class DataConfig(BaseModel):
    transform: DataTransform

    def __call__(self, split: str = "train", transform_kwargs={}, **kwargs) -> Any:
        raise NotImplementedError


class ModelConfig(BaseModel): ...


class DummyModelConfig(ModelConfig): ...


class LaunchConfig(BaseModel):
    exp: str = Field(..., description="Name of the experiment", frozen=True)
    seed: int | None = None
    auto_tag_run: bool = False
    eval: bool = False
    debug: bool = False
    timestamp: str | None = None
    log: LoggingConfig
    wandb: WandbConfig
    train: TrainConfig
    data: DataConfig
    model: ModelConfig

    def model_post_init(self, __context: Any) -> None:
        is_multinode = (
            "SLURM_NODELIST" in os.environ and len(os.environ["SLURM_NODELIST"].split(",")) > 1
        )
        if is_multinode:
            assert self.timestamp is not None, (
                'Timestamp must be provided for multi-node training, eg., --timestamp=$(date +"%y%m%d%H%M")'
            )

        def extract_timestamp(folder_name):
            parts = folder_name.split(".")
            return parts[-1] if len(parts) > 1 else ""

        if self.train.resume_from_checkpoint == "latest":
            auto_resume_success = False
            trainer_dir = os.path.join(self.train.output_dir, self.train.name)
            if os.path.exists(trainer_dir):
                runs = dict(
                    sorted(
                        {
                            extract_timestamp(f): os.path.join(trainer_dir, f)
                            for f in os.listdir(trainer_dir)
                        }.items(),
                        reverse=True,
                    )
                )
                if self.timestamp is not None and self.timestamp in runs:
                    print(f"Will resume latest run with specified timestamp: {self.timestamp}")
                    self.train.resume_from_checkpoint = runs[self.timestamp]
                    auto_resume_success = True
            if not auto_resume_success:
                self.train.resume_from_checkpoint = None
        if self.timestamp is None:
            self.timestamp = datetime.datetime.now().strftime("%y%m%d%H%M")
