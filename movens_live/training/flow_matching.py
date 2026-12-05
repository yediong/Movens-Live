from __future__ import annotations
import os
import threading
from pathlib import Path
import torch
import numpy as np
import torch.nn.functional as F
from typing import Any, TYPE_CHECKING
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoProcessor,
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
)

if TYPE_CHECKING:
    from movens_live.config.motion import MotionGeneratorConfig
from movens_live.config.data import SessionDataConfig
from accelerate import Accelerator
from movens_live.utils import initialize_overwatch

overwatch = initialize_overwatch(__name__)
from .trainer import Trainer
from movens_live.training.distributed_flow_sampling import (
    DelaySamplingConfig,
    DistributedFlowRandomSampler,
    FlowRandomBatch,
)


class FlowMatchingTrainer(Trainer):
    TASK_FAMILY_TO_ID = {"text": 0, "audio": 1, "video": 2}
    TEMPLATE_TO_ID = {
        "text": 0,
        "audio_text": 1,
        "audio_only": 2,
        "audio_command_text": 3,
        "audio_command_only": 4,
        "video_text": 5,
        "video_only": 6,
        "video_clip_text": 7,
        "video_clip_only": 8,
    }

    def __init__(self, cfg, device: torch.device):
        super().__init__(cfg, device)
        self.noise_scheduler_name = self.model_cfg.noise_scheduler
        self.train_diffusion_steps = self.model_cfg.train_diffusion_steps
        self.eval_diffusion_steps = self.model_cfg.eval_diffusion_steps
        self.ac_chunk = self.model_cfg.action_chunk_size
        self.ac_dim = self.model_cfg.action_dim
        self.flow_random_sampler: DistributedFlowRandomSampler | None = None
        self.eval_flow_random_sampler: DistributedFlowRandomSampler | None = None
        self.rtc_train_overlap = 0
        if self.model_cfg.rtc:
            action_exec_horizon = int(self.model_cfg.action_exec_horizon)
            if not 0 < action_exec_horizon < self.ac_chunk:
                raise ValueError(
                    f"RTC requires 0 < action_exec_horizon < action_chunk_size, got action_exec_horizon={action_exec_horizon}, action_chunk_size={self.ac_chunk}"
                )
            self.rtc_train_overlap = self.ac_chunk - action_exec_horizon
            if self.rtc_train_overlap >= int(self.model_cfg.max_delay):
                raise ValueError(
                    f"RTC deployment overlap must be smaller than max_delay, got overlap={self.rtc_train_overlap}, max_delay={self.model_cfg.max_delay}"
                )
            overwatch.info(
                f"RTC training uses the deployment overlap: chunk={self.ac_chunk}, execute={action_exec_horizon}, known_prefix={self.rtc_train_overlap}, new_postfix={action_exec_horizon}"
            )
        data_prefix_frames = int(getattr(self.data_cfg.transform.repack, "rtc_prefix_frames", 0))
        expected_data_prefix = self.rtc_train_overlap if self.model_cfg.rtc else 0
        if data_prefix_frames != expected_data_prefix:
            raise ValueError(
                f"RTC model/data prefix mismatch: model_overlap={expected_data_prefix}, data_rtc_prefix_frames={data_prefix_frames}. Set --data.transform.repack.rtc-prefix-frames to action_chunk_size - action_exec_horizon."
            )
        self.maxmin = self.data_cfg.transform.field
        self._eval_oss_batch_sampling = False
        self._eval_batches_per_rank: int | None = None
        self._eval_global_batches: int | None = None
        self._eval_prefetched_iterators: dict[str, Any] = {}
        self._last_eval_used_cpu_prefetch = False
        self._eval_stage_thread: threading.Thread | None = None
        self._eval_stage_error: str | None = None
        self._eval_stage_dir: Path | None = None
        self._eval_stage_mapping: dict[str, str] = {}
        self._eval_stage_items: list[tuple[str, Any, Any]] = []
        self._eval_stage_started_at: float | None = None
        self._eval_cpu_batch_cache: dict[str, list[Any]] = {}
        self._eval_batch_prefetch_threads: dict[str, threading.Thread] = {}
        self._eval_batch_prefetch_errors: dict[str, str] = {}
        self._eval_batch_prefetch_stats: dict[str, tuple[int, int, float]] = {}
        self._eval_batch_prefetch_started_at: float | None = None
        self._eval_batch_cache_lock = threading.Lock()
        self._eval_batch_cache_reported = False
        if self.model_cfg.action_dim == 7:
            w_xyz, w_rpy, w_gripper = self.model_cfg.loss_w
            self.loss_w = (
                torch.from_numpy(np.array([w_xyz] * 3 + [w_rpy] * 3 + [w_gripper]))
                .float()
                .to(self.device)
            )
        else:
            self.loss_w = torch.tensor(
                [1.0 / self.model_cfg.action_dim] * self.model_cfg.action_dim, dtype=torch.float32
            ).to(self.device)
        assert self.loss_w.sum() == 1.0, "Weights better sum to 1.0 to keep loss range consistent"
        self.loss_group_w = self._build_group_loss_weight()
        if self.noise_scheduler_name == "ddpm":
            from diffusers.schedulers.scheduling_ddim import DDIMScheduler

            self.noise_scheduler = DDIMScheduler(
                num_train_timesteps=self.train_diffusion_steps,
                beta_start=0.0001,
                beta_end=0.02,
                beta_schedule="squaredcos_cap_v2",
                clip_sample=True,
                set_alpha_to_one=True,
                steps_offset=0,
                prediction_type="epsilon",
            )
        elif self.noise_scheduler_name == "flow":
            from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
                FlowMatchEulerDiscreteScheduler,
            )

            self.noise_scheduler = FlowMatchEulerDiscreteScheduler(
                num_train_timesteps=self.train_diffusion_steps
            )
        assert self.train_cfg.mixed_precision == "bf16", (
            "keep qwen3vl in bf16 while training action header in fp32"
        )

    @property
    def data_cfg(self) -> SessionDataConfig:
        return self.cfg.data

    @property
    def model_cfg(self) -> MotionGeneratorConfig:
        return self.cfg.model

    def _action_group_losses(self, loss_by_dim: torch.Tensor) -> dict[str, torch.Tensor]:
        if loss_by_dim.shape[-1] == 40:
            group_slices = {
                "joint_abs": slice(0, 29),
                "root_delta_xy": slice(29, 31),
                "root_rot6d_anchor": slice(31, 37),
                "root_height": slice(37, 38),
                "foot_contact": slice(38, 40),
            }
        elif loss_by_dim.shape[-1] == 39:
            group_slices = {
                "joint_abs": slice(0, 29),
                "root_delta_xy": slice(29, 31),
                "root_rot5_delta": slice(31, 36),
                "root_height": slice(36, 37),
                "foot_contact": slice(37, 39),
            }
        elif loss_by_dim.shape[-1] == 70:
            group_slices = {
                "joint_abs": slice(0, 29),
                "joint_delta": slice(29, 58),
                "root_delta_local": slice(58, 61),
                "root_rot6d_delta": slice(61, 67),
                "root_height": slice(67, 68),
                "foot_contact": slice(68, 70),
            }
        else:
            return {}
        return {
            f"loss_group/{name}": loss_by_dim[group_slice].mean()
            for name, group_slice in group_slices.items()
        }

    @staticmethod
    def _masked_action_loss_by_dim(
        loss_action: torch.Tensor, action_mask: torch.Tensor, reference_frames: int
    ) -> torch.Tensor:
        if loss_action.ndim != 3:
            raise ValueError(
                f"action loss must have shape (batch, time, dim), got {tuple(loss_action.shape)}"
            )
        if int(reference_frames) <= 0:
            raise ValueError(f"reference_frames must be positive, got {reference_frames}")
        mask = action_mask.to(device=loss_action.device, dtype=loss_action.dtype)
        if mask.ndim == 2:
            mask = mask.unsqueeze(-1).expand_as(loss_action)
        elif mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask.expand_as(loss_action)
        if mask.ndim != 3 or tuple(mask.shape) != tuple(loss_action.shape):
            raise ValueError(
                f"actions_mask must match action loss as (B,T,D) or (B,T): mask={tuple(mask.shape)}, loss={tuple(loss_action.shape)}"
            )
        valid_count = mask.sum(dim=1)
        per_sample_dim = (loss_action * mask).sum(dim=1)
        per_sample_dim = per_sample_dim / valid_count.clamp_min(1.0)
        per_sample_dim = torch.where(
            valid_count > 0, per_sample_dim, torch.zeros_like(per_sample_dim)
        )
        return (per_sample_dim * float(reference_frames)).mean(dim=0)

    def _build_group_loss_weight(self) -> torch.Tensor:
        loss_group_w = torch.ones(
            self.model_cfg.action_dim, dtype=torch.float32, device=self.device
        )
        group_cfg = self.train_cfg.loss_group_weight
        if self.model_cfg.action_dim == 40:
            for name, part in {
                "joint_abs": slice(0, 29),
                "root_delta_xy": slice(29, 31),
                "root_rot5_delta": slice(31, 37),
                "root_height": slice(37, 38),
                "foot_contact": slice(38, 40),
            }.items():
                loss_group_w[part] = float(getattr(group_cfg, name)) * (40 / 39)
            loss_group_w[31:37] *= 5 / 6
            return loss_group_w
        elif self.model_cfg.action_dim == 39:
            group_slices = {
                "joint_abs": slice(0, 29),
                "root_delta_xy": slice(29, 31),
                "root_rot5_delta": slice(31, 36),
                "root_height": slice(36, 37),
                "foot_contact": slice(37, 39),
            }
        elif self.model_cfg.action_dim == 70:
            group_slices = {
                "joint_abs": slice(0, 29),
                "joint_delta": slice(29, 58),
                "root_delta_local": slice(58, 61),
                "root_rot6d_delta": slice(61, 67),
                "root_height": slice(67, 68),
                "foot_contact": slice(68, 70),
            }
        else:
            return loss_group_w
        for group_name, group_slice in group_slices.items():
            loss_group_w[group_slice] = float(getattr(group_cfg, group_name))
        return loss_group_w

    def _batch_label(self, batch: dict[str, Any], key: str) -> str:
        value = batch.get(key, "")
        if isinstance(value, list) and value:
            return str(value[0])
        if isinstance(value, str):
            return value
        return ""

    def _init_task_metric_tensors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        task_loss_sums = torch.zeros(
            len(self.TASK_FAMILY_TO_ID), device=self.device, dtype=torch.float32
        )
        task_loss_counts = torch.zeros(
            len(self.TASK_FAMILY_TO_ID), device=self.device, dtype=torch.float32
        )
        template_loss_sums = torch.zeros(
            len(self.TEMPLATE_TO_ID), device=self.device, dtype=torch.float32
        )
        template_loss_counts = torch.zeros(
            len(self.TEMPLATE_TO_ID), device=self.device, dtype=torch.float32
        )
        return (task_loss_sums, task_loss_counts, template_loss_sums, template_loss_counts)

    def _accumulate_task_metrics(
        self,
        batch: dict[str, Any],
        loss_value: torch.Tensor,
        batch_size: int,
        task_loss_sums: torch.Tensor,
        task_loss_counts: torch.Tensor,
        template_loss_sums: torch.Tensor,
        template_loss_counts: torch.Tensor,
    ) -> None:
        task_family = self._batch_label(batch, "task_family")
        if task_family in self.TASK_FAMILY_TO_ID:
            task_id = self.TASK_FAMILY_TO_ID[task_family]
            task_loss_sums[task_id] += loss_value.detach().float() * float(batch_size)
            task_loss_counts[task_id] += float(batch_size)
        task_name = self._batch_label(batch, "task_name")
        if task_name in self.TEMPLATE_TO_ID:
            template_id = self.TEMPLATE_TO_ID[task_name]
            template_loss_sums[template_id] += loss_value.detach().float() * float(batch_size)
            template_loss_counts[template_id] += float(batch_size)

    def _skip_vlm_model(self) -> bool:
        value = str(os.environ.get("MOVENS_SKIP_VLM_MODEL", "")).strip().lower()
        return value in {"1", "true", "yes", "on"}

    def init_vlm_models(self):
        model_path = self.model_cfg.model_name_or_path
        model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        model_type = str(getattr(model_config, "model_type", "")).lower()
        if not hasattr(model_config, "hidden_size"):
            text_config = getattr(model_config, "text_config", None)
            if text_config is None:
                thinker_config = getattr(model_config, "thinker_config", None)
                if isinstance(thinker_config, dict):
                    text_config = thinker_config.get("text_config", thinker_config)
                else:
                    text_config = getattr(thinker_config, "text_config", thinker_config)
            if isinstance(text_config, dict):
                model_config.hidden_size = text_config.get("hidden_size")
            else:
                model_config.hidden_size = getattr(text_config, "hidden_size", None)
        if model_config.hidden_size is None:
            raise ValueError(f"Cannot determine VLM hidden_size from {model_path}")
        if self._skip_vlm_model():
            overwatch.info(
                f"Skipping VLM backbone load for cached hidden-state training: model_type={model_type}, hidden_size={model_config.hidden_size}"
            )
            if "omni" in model_type:
                self.vlm_processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
            elif model_type == "qwen3_vl":
                self.vlm_processor = AutoProcessor.from_pretrained(
                    model_path, trust_remote_code=True
                )
            else:
                raise ValueError(f"Unsupported VLM model_type={model_type!r} from {model_path}")
            self.tokenizer = self.vlm_processor.tokenizer
            self._vlm_config = model_config
            return None
        overwatch.info(f"Loading VLM backbone from {model_path}")
        if "omni" in model_type:
            vlm_model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                model_path, attn_implementation="flash_attention_2", dtype=torch.bfloat16
            )
            self.vlm_processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
        elif model_type == "qwen3_vl":
            vlm_model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_path, attn_implementation="flash_attention_2", dtype=torch.bfloat16
            )
            self.vlm_processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        else:
            raise ValueError(f"Unsupported VLM model_type={model_type!r} from {model_path}")
        if not hasattr(vlm_model.config, "hidden_size"):
            vlm_model.config.hidden_size = vlm_model.config.text_config.hidden_size
        self.tokenizer = self.vlm_processor.tokenizer
        assert self.cfg.train.lora == False
        overwatch.info(
            f"Loaded VLM model_type={model_type}, hidden_size={vlm_model.config.hidden_size}"
        )
        return vlm_model

    def init_qwen2_5omni_models(self):
        return self.init_vlm_models()

    def create_optimizers(self):
        action_header_params = []
        vlm_model_params = []
        control_head_params = []
        other_params = []
        speech_qa_params = []
        control_lr_multiplier = float(getattr(self.cfg.train, "control_head_lr_multiplier", 1.0))
        separate_control_head = control_lr_multiplier != 1.0
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("qa_model."):
                speech_qa_params.append(param)
            elif name.startswith("action_header."):
                action_header_params.append(param)
            elif name.startswith("vlm_model."):
                if self.model_cfg.tune_vlm:
                    vlm_model_params.append(param)
            elif separate_control_head and name.startswith("control_head."):
                control_head_params.append(param)
            else:
                other_params.append(param)
        param_groups = []
        if action_header_params:
            param_groups.append(
                {
                    "params": action_header_params,
                    "lr": self.cfg.train.learning_rate,
                    "group_name": "action_header",
                }
            )
        if vlm_model_params:
            param_groups.append(
                {
                    "params": vlm_model_params,
                    "lr": self.model_cfg.lang_backbone_lr,
                    "group_name": "vlm_model",
                }
            )
        if control_head_params:
            param_groups.append(
                {
                    "params": control_head_params,
                    "lr": self.cfg.train.learning_rate * control_lr_multiplier,
                    "group_name": "control_head",
                }
            )
        if other_params:
            param_groups.append(
                {"params": other_params, "lr": self.cfg.train.learning_rate, "group_name": "other"}
            )
        optimizer_kwargs = dict(self.cfg.train.lr_scheduler_kwargs)
        if speech_qa_params:
            qa_lr = float(self.cfg.train.speech_qa_learning_rate)
            qa_warmup = int(self.cfg.train.speech_qa_warmup_updates)
            if qa_lr <= 0 or qa_warmup < 0:
                raise ValueError("Invalid independent QA learning rate / warmup")
            param_groups.append(
                dict(
                    params=speech_qa_params,
                    lr=qa_lr,
                    group_name="speech_qa",
                    betas=(0.9, 0.95),
                    weight_decay=0.01,
                    qa_base_lr=qa_lr,
                    qa_warmup_updates=qa_warmup,
                    qa_updates=0,
                )
            )
        if self.cfg.train.optimizer_foreach is not None:
            optimizer_kwargs["foreach"] = self.cfg.train.optimizer_foreach
        optimizer_class = torch.optim.AdamW
        if os.environ.get("MOVENS_ZERO1_ADAMW", "0") == "1":
            from movens_live.training.sharded_adamw import ShardedAdamW

            optimizer_class = ShardedAdamW
        self.optimizer = optimizer_class(param_groups, **optimizer_kwargs)

    def create_lr_schedulers(
        self, num_training_steps: int | None = None, optimizer: torch.optim.Optimizer | None = None
    ):
        from transformers.optimization import get_scheduler

        assert num_training_steps is not None
        scheduler_specific_kwargs = dict(self.cfg.train.scheduler_specific_kwargs)
        min_lr_rate = getattr(self.cfg.train, "cosine_min_lr_rate", None)
        if min_lr_rate is not None:
            scheduler_specific_kwargs.pop("min_lr", None)
            scheduler_specific_kwargs["min_lr_rate"] = float(min_lr_rate)
        self.lr_scheduler = get_scheduler(
            self.cfg.train.lr_scheduler_type,
            num_training_steps=num_training_steps * self.world_size,
            optimizer=optimizer if optimizer is not None else self.optimizer,
            num_warmup_steps=self.num_warmup_steps * self.world_size,
            scheduler_specific_kwargs=scheduler_specific_kwargs,
        )

    def create_optimizer_and_scheduler(self, num_training_steps: int | None = None):
        optimizer = self.create_optimizers()
        self.create_lr_schedulers(num_training_steps=num_training_steps, optimizer=optimizer)

    def create_datasets(self):
        transform_kwargs = dict(vlm_processor=self.vlm_processor)
        self.train_dataset = self.data_cfg(split="train", transform_kwargs=transform_kwargs)
        self.val_dataset = self.data_cfg(split="val", transform_kwargs=transform_kwargs)
        return (self.train_dataset, self.val_dataset)

    def prepare(self, accelerator: Accelerator) -> DataLoader:
        from movens_live.data.dataset import MixtureDataset

        self.model, self.optimizer, self.lr_scheduler = accelerator.prepare(
            self.model, self.optimizer, self.lr_scheduler
        )
        if not (
            isinstance(self.train_dataset, MixtureDataset)
            and getattr(self.data_cfg, "sampler", None) is not None
        ):
            self.train_dataloader = accelerator.prepare(self.train_dataloader)
        if self.model_cfg.gradient_checkpointing and self.model_cfg.tune_vlm:
            if self.train_cfg.data_parallel == "deepspeed":
                assert "DeepSpeedEngine" in self.model.__class__.__name__, (
                    "deepspeed is not properly initialized!"
                )
                model_for_gc = self.model
            else:
                model_for_gc = accelerator.unwrap_model(self.model)
            vlm_model = model_for_gc.vlm_model
            if hasattr(vlm_model, "config"):
                vlm_model.config.use_cache = False
            if hasattr(vlm_model, "gradient_checkpointing_enable"):
                try:
                    vlm_model.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                except TypeError:
                    vlm_model.gradient_checkpointing_enable()
            if hasattr(vlm_model, "enable_input_require_grads"):
                vlm_model.enable_input_require_grads()
            else:
                input_embeddings = vlm_model.get_input_embeddings()
                if not getattr(input_embeddings, "_psi_input_require_grads_hook", False):

                    def make_inputs_require_grad(module, input, output):
                        output.requires_grad_(True)

                    input_embeddings.register_forward_hook(make_inputs_require_grad)
                    input_embeddings._psi_input_require_grads_hook = True
            overwatch.info("VLM gradient checkpointing enabled")
        val_dataloader = getattr(self, "val_dataloader", None)
        if isinstance(val_dataloader, dict):
            self.val_dataloader = {
                task_name: accelerator.prepare(dataloader)
                for task_name, dataloader in val_dataloader.items()
            }
        elif val_dataloader is not None:
            self.val_dataloader = accelerator.prepare(self.val_dataloader)
        if self.cfg.train.overfit_single_batch:
            overwatch.warning(
                "Overfitting a single batch: reusing first batch every step. set cfg.data.image_aug = False for true memorization."
            )
            first_batch = next(iter(self.train_dataloader))

            class SingleBatchLoader:
                def __iter__(self):
                    while True:
                        yield first_batch

                def __len__(self):
                    return 1

            self.train_dataloader = SingleBatchLoader()
            self.val_dataloader = SingleBatchLoader()
        if self.noise_scheduler_name == "flow":
            sigma_min = float(os.environ.get("MOVENS_FLOW_SIGMA_MIN", "0.05"))
            sigma_max = float(os.environ.get("MOVENS_FLOW_SIGMA_MAX", "1.0"))
            delay_policy = (
                DelaySamplingConfig.uniform(int(self.model_cfg.max_delay))
                if self.model_cfg.rtc
                else None
            )
            self.flow_random_sampler = DistributedFlowRandomSampler(
                seed=int(self.cfg.seed or 0),
                rank=int(accelerator.process_index),
                world_size=int(accelerator.num_processes),
                sigma_min=sigma_min,
                sigma_max=sigma_max,
                delay=delay_policy,
            )
            accelerator.register_for_checkpointing(self.flow_random_sampler)
            overwatch.info(
                f"Distributed flow RNG enabled: rank={accelerator.process_index}/{accelerator.num_processes} sigma=[{sigma_min:.4f},{sigma_max:.4f}) stratified_global_batch=1 noise_rank_independent=1 rtc_delay=uniform[0,{int(self.model_cfg.max_delay)})"
            )
        self.accelerator = accelerator
        return self.train_dataloader

    @torch.no_grad()
    def inference(self, eval_model, repacked_batch):
        traj2ds = repacked_batch["traj2ds"] if "traj2ds" in repacked_batch else None
        obs = repacked_batch["states"]
        bsz = obs.shape[0]
        action_samples = torch.randn(bsz, self.ac_chunk, self.ac_dim, device=self.device)
        self.noise_scheduler.set_timesteps(self.eval_diffusion_steps)
        for timestep in self.noise_scheduler.timesteps:
            batched_timestep = timestep.expand(bsz).to(self.device)
            model_pred = eval_model(
                input_ids=repacked_batch["input_ids"],
                attention_mask=repacked_batch["attention_mask"],
                pixel_values=repacked_batch.get("pixel_values", None),
                image_grid_thw=repacked_batch.get("image_grid_thw", None),
                input_features=repacked_batch.get("input_features", None),
                feature_attention_mask=repacked_batch.get("feature_attention_mask", None),
                audio_feature_lengths=repacked_batch.get("audio_feature_lengths", None),
                vlm_hidden_states=repacked_batch.get("vlm_hidden_states", None),
                pixel_values_videos=repacked_batch.get("pixel_values_videos", None),
                video_grid_thw=repacked_batch.get("video_grid_thw", None),
                video_second_per_grid=repacked_batch.get("video_second_per_grid", None),
                action_samples=action_samples,
                states=obs,
                timestep=batched_timestep,
                traj2ds=traj2ds,
                progress=repacked_batch.get("progress", None),
                future_progress=repacked_batch.get("future_progress", None),
                return_dict=True,
            ).action
            action_samples = self.noise_scheduler.step(
                model_output=model_pred, timestep=timestep, sample=action_samples
            ).prev_sample
        return action_samples

    def save_checkpoint(self, global_step: int) -> str | None:
        save_dir = os.path.join(self.project_dir, "checkpoints")
        os.makedirs(save_dir, exist_ok=True)
        ckpt_dir = os.path.join(save_dir, f"ckpt_{global_step}")
        return super().save_checkpoint(global_step)

    @staticmethod
    def _cpu_batch_nbytes(value: Any) -> int:
        if isinstance(value, torch.Tensor):
            return int(value.numel() * value.element_size())
        if isinstance(value, np.ndarray):
            return int(value.nbytes)
        if isinstance(value, dict):
            return sum((FlowMatchingTrainer._cpu_batch_nbytes(item) for item in value.values()))
        if isinstance(value, (list, tuple)):
            return sum((FlowMatchingTrainer._cpu_batch_nbytes(item) for item in value))
        return 0

    def _forward_and_loss_rtc_random_prefix(self, model, batch) -> dict[str, torch.Tensor]:
        actions = batch["actions"]
        batch_size, action_horizon, action_dim = actions.shape
        active_flow_sampler = (
            self.flow_random_sampler if bool(model.training) else self.eval_flow_random_sampler
        )
        if active_flow_sampler is None:
            mode = "training" if bool(model.training) else "evaluation"
            raise RuntimeError(f"Flow RNG was not initialized for RTC {mode}.")
        flow_random_batch = active_flow_sampler.sample_like(actions)
        if flow_random_batch.delay is None:
            raise RuntimeError("RTC flow sampling requires a random prefix delay")
        delays = flow_random_batch.delay
        max_delay = int(self.model_cfg.max_delay)
        if bool(((delays < 0) | (delays >= max_delay)).any().item()):
            raise RuntimeError(
                f"RTC delays must satisfy 0 <= delay < {max_delay}, got={delays.tolist()}"
            )
        prefix_mask = torch.arange(action_horizon, device=actions.device)[None, :] < delays[:, None]
        sigma_by_frame = torch.where(
            prefix_mask,
            torch.zeros((), device=actions.device, dtype=torch.float32),
            flow_random_batch.sigmas[:, None],
        )
        timesteps = sigma_by_frame * self.train_diffusion_steps
        sigma_action = sigma_by_frame[:, :, None]
        noisy_actions = (1 - sigma_action) * actions + sigma_action * flow_random_batch.noise
        target_action = flow_random_batch.noise - actions
        model_output = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            pixel_values=batch.get("pixel_values", None),
            image_grid_thw=batch.get("image_grid_thw", None),
            input_features=batch.get("input_features", None),
            feature_attention_mask=batch.get("feature_attention_mask", None),
            audio_feature_lengths=batch.get("audio_feature_lengths", None),
            vlm_hidden_states=batch.get("vlm_hidden_states", None),
            pixel_values_videos=batch.get("pixel_values_videos", None),
            video_grid_thw=batch.get("video_grid_thw", None),
            video_second_per_grid=batch.get("video_second_per_grid", None),
            action_samples=noisy_actions,
            known_action_prefix=None,
            states=batch["states"],
            timestep=timesteps,
            traj2ds=batch.get("traj2ds", None),
            progress=batch.get("progress", None),
            future_progress=batch.get("future_progress", None),
            return_dict=True,
        )
        action_pred = model_output.action
        if action_pred.shape != target_action.shape:
            raise RuntimeError(
                f"RTC full-horizon prediction/target shape mismatch: prediction={tuple(action_pred.shape)}, target={tuple(target_action.shape)}"
            )
        action_mask = batch.get("actions_mask", torch.ones_like(actions))
        action_mask = action_mask * (~prefix_mask)[:, :, None].to(action_mask.dtype)
        valid_supervision = (action_mask.reshape(batch_size, action_horizon, -1) > 0).any(dim=2)
        if bool((valid_supervision.sum(dim=1) == 0).any().item()):
            raise RuntimeError("RTC random prefix produced a sample with no valid supervised frame")
        loss_action = F.mse_loss(action_pred.float(), target_action.float(), reduction="none")
        loss_action_by_dim = (loss_action * action_mask).sum(dim=1).mean(dim=0)
        loss_action = (loss_action_by_dim * self.loss_w * self.loss_group_w).sum()
        group_losses = self._action_group_losses(loss_action_by_dim)
        return {"loss": loss_action, **group_losses}

    def _forward_and_loss_single(self, model, batch) -> dict[str, torch.Tensor]:
        bsz, *_, h, w = batch["actions"].shape
        if self.model_cfg.rtc:
            if self.noise_scheduler_name != "flow":
                raise ValueError(
                    "RTC training in posttrain_v1 currently supports flow scheduler only"
                )
            return self._forward_and_loss_rtc_random_prefix(model, batch)
        known_action_prefix = None
        flow_random_batch: FlowRandomBatch | None = None
        gen = None
        if self.noise_scheduler_name == "ddpm":
            timesteps = torch.randint(
                low=0, high=self.train_diffusion_steps, size=(bsz,), device=self.device
            ).long()
        elif self.noise_scheduler_name == "flow":
            active_flow_sampler = (
                self.flow_random_sampler if bool(model.training) else self.eval_flow_random_sampler
            )
            if active_flow_sampler is not None:
                flow_random_batch = active_flow_sampler.sample_like(batch["actions"])
                sigmas = flow_random_batch.sigmas
            elif bool(model.training):
                if self.flow_random_sampler is None:
                    raise RuntimeError(
                        "Flow RNG was not initialized. Call trainer.prepare() before training."
                    )
            else:
                raise RuntimeError(
                    "Flow evaluation RNG was not initialized. Call trainer.evaluate() instead of invoking an eval forward directly."
                )
            sample_timesteps = sigmas * self.train_diffusion_steps
            timesteps = sample_timesteps
            sigmas = sigmas.view(-1, 1, 1)
        else:
            raise ValueError(f"Unknown noise scheduler: {self.noise_scheduler_name}")
        if flow_random_batch is not None:
            noise_action = flow_random_batch.noise
        else:
            noise_action = torch.randn(
                batch["actions"].shape,
                device=self.device,
                generator=gen,
                dtype=batch["actions"].dtype,
            )
        if self.noise_scheduler_name == "ddpm":
            noisy_actions = self.noise_scheduler.add_noise(
                batch["actions"], noise_action, timesteps
            )
            target_action = noise_action
        elif self.noise_scheduler_name == "flow":
            noisy_actions = (1 - sigmas) * batch["actions"] + sigmas * noise_action
            target_action = noise_action - batch["actions"]
        else:
            raise ValueError
        model_output = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            pixel_values=batch.get("pixel_values", None),
            image_grid_thw=batch.get("image_grid_thw", None),
            input_features=batch.get("input_features", None),
            feature_attention_mask=batch.get("feature_attention_mask", None),
            audio_feature_lengths=batch.get("audio_feature_lengths", None),
            vlm_hidden_states=batch.get("vlm_hidden_states", None),
            pixel_values_videos=batch.get("pixel_values_videos", None),
            video_grid_thw=batch.get("video_grid_thw", None),
            video_second_per_grid=batch.get("video_second_per_grid", None),
            action_samples=noisy_actions,
            known_action_prefix=known_action_prefix,
            states=batch["states"],
            timestep=timesteps,
            traj2ds=batch["traj2ds"] if "traj2ds" in batch else None,
            progress=batch.get("progress", None),
            future_progress=batch.get("future_progress", None),
            return_dict=True,
        )
        action_pred = model_output.action
        action_mask = batch.get("actions_mask", torch.ones_like(batch["actions"]))
        loss_action = F.mse_loss(action_pred.float(), target_action.float(), reduction="none")
        loss_action_by_dim = self._masked_action_loss_by_dim(
            loss_action, action_mask, reference_frames=int(action_pred.shape[1])
        )
        loss_action = (loss_action_by_dim * self.loss_w * self.loss_group_w).sum()
        group_losses = self._action_group_losses(loss_action_by_dim)
        return {"loss": loss_action, **group_losses}

    def forward_and_loss(self, model, batch) -> dict[str, torch.Tensor]:
        task_batches = batch.get("task_batches", None)
        if not isinstance(task_batches, dict):
            losses = self._forward_and_loss_single(model, batch)
            task_loss_sums, task_loss_counts, template_loss_sums, template_loss_counts = (
                self._init_task_metric_tensors()
            )
            self._accumulate_task_metrics(
                batch,
                losses["loss"],
                int(batch["actions"].shape[0]),
                task_loss_sums,
                task_loss_counts,
                template_loss_sums,
                template_loss_counts,
            )
            return {
                **losses,
                "_task_loss_sums": task_loss_sums,
                "_task_loss_counts": task_loss_counts,
                "_template_loss_sums": template_loss_sums,
                "_template_loss_counts": template_loss_counts,
            }
        total_batch_size = sum(
            (int(task_batch["actions"].shape[0]) for task_batch in task_batches.values())
        )
        if total_batch_size <= 0:
            raise ValueError("Empty mixed batch received in forward_and_loss")
        task_loss_sums, task_loss_counts, template_loss_sums, template_loss_counts = (
            self._init_task_metric_tensors()
        )
        total_loss = None
        merged_group_losses: dict[str, torch.Tensor] = {}
        for task_batch in task_batches.values():
            task_batch_size = int(task_batch["actions"].shape[0])
            task_weight = float(task_batch_size) / float(total_batch_size)
            task_losses = self._forward_and_loss_single(model, task_batch)
            weighted_loss = task_losses["loss"] * task_weight
            total_loss = weighted_loss if total_loss is None else total_loss + weighted_loss
            for loss_name, loss_value in task_losses.items():
                if loss_name == "loss":
                    continue
                merged_group_losses[loss_name] = (
                    loss_value * task_weight
                    if loss_name not in merged_group_losses
                    else merged_group_losses[loss_name] + loss_value * task_weight
                )
            self._accumulate_task_metrics(
                task_batch,
                task_losses["loss"],
                task_batch_size,
                task_loss_sums,
                task_loss_counts,
                template_loss_sums,
                template_loss_counts,
            )
        assert total_loss is not None
        return {
            "loss": total_loss,
            **merged_group_losses,
            "_task_loss_sums": task_loss_sums,
            "_task_loss_counts": task_loss_counts,
            "_template_loss_sums": template_loss_sums,
            "_template_loss_counts": template_loss_counts,
        }
