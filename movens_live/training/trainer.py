from __future__ import annotations
from typing import Union, Optional, Any, TYPE_CHECKING
from pathlib import Path
import torch
import math
from copy import copy
from abc import ABC, abstractmethod

if TYPE_CHECKING:
    from movens_live.config.config import LaunchConfig, TrainConfig, LoggingConfig
    from movens_live.config.config import DataConfig
from accelerate import Accelerator
from transformers.trainer_utils import PredictionOutput
from transformers.optimization import get_scheduler
from torch.optim import Optimizer
from movens_live.utils import snake_to_pascal
from movens_live.checkpoint_mirror import (
    publication_lock,
    mark_complete,
    atomic_json,
    prune_checkpoints,
    start_checkpoint_mirror,
)
import os
import re
import importlib
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
import numpy as np
import accelerate
import random
import shutil
import json
import time
from movens_live.utils import initialize_overwatch

overwatch = initialize_overwatch(__name__)


def _is_meaningful_eval_improvement(
    metric_value: float, best_metric: float, min_relative_delta: float
) -> tuple[bool, float]:
    current = float(metric_value)
    best = float(best_metric)
    relative = float(min_relative_delta)
    if not np.isfinite(current) or not np.isfinite(relative) or relative < 0.0:
        raise ValueError(
            f"Best-checkpoint metric and relative delta must be finite; metric={current} relative_delta={relative}"
        )
    required = abs(best) * relative if np.isfinite(best) else 0.0
    return (current < best - required, required)


def _remove_checkpoint_tree_best_effort(
    path: str, *, attempts: int = 3, delay_seconds: float = 0.2
) -> bool:
    for attempt in range(max(int(attempts), 1)):
        try:
            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return True
        except OSError as exc:
            if attempt + 1 >= max(int(attempts), 1):
                overwatch.warning(
                    f"Checkpoint cleanup was deferred because the directory is still busy: {path} ({type(exc).__name__}: {exc})"
                )
                return False
            time.sleep(max(float(delay_seconds), 0.0))
    return False


def _atomic_publish_checkpoint_directory(
    tmp_checkpoint_dir: str, checkpoint_dir: str, *, global_step: int
) -> str | None:
    with publication_lock(Path(checkpoint_dir).parent, exclusive=True):
        retired_dir: str | None = None
        if os.path.lexists(checkpoint_dir):
            retired_dir = (
                f"{checkpoint_dir}_retired_{int(global_step)}_{os.getpid()}_{time.time_ns()}"
            )
            os.replace(checkpoint_dir, retired_dir)
        try:
            os.replace(tmp_checkpoint_dir, checkpoint_dir)
        except BaseException:
            if (
                retired_dir is not None
                and os.path.lexists(retired_dir)
                and (not os.path.lexists(checkpoint_dir))
            ):
                os.replace(retired_dir, checkpoint_dir)
            raise
        if retired_dir is not None:
            _remove_checkpoint_tree_best_effort(retired_dir)
        return retired_dir


def worker_init_fn(worker_id):
    from movens_live.distributed_failure import arm_parent_death

    arm_parent_death()
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)
    try:
        worker_threads = max(int(os.environ.get("MOVENS_WORKER_TORCH_THREADS", "1")), 1)
        torch.set_num_threads(worker_threads)
    except (TypeError, ValueError, RuntimeError):
        pass


class Trainer(ABC):
    cfg: LaunchConfig
    model: Any
    optimizer: torch.optim.Optimizer
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler
    train_dataset: Dataset
    val_dataset: Optional[Dataset]

    def __init__(self, cfg: LaunchConfig, device: Union[torch.device, int]):
        self.device = torch.device(device)
        self.cfg = cfg
        if cfg.train.mixed_precision == "fp16":
            self.dtype = torch.float16
        elif cfg.train.mixed_precision == "bf16":
            self.dtype = torch.bfloat16
        else:
            self.dtype = torch.float32
        self.timestamp = self.cfg.timestamp

    @classmethod
    def instantiate(cls, cfg: LaunchConfig, device: Union[torch.device, int]) -> "Trainer":
        trainer_name = cfg.train.name
        try:
            parts = re.split("[-_]", trainer_name)
            trainer_name = "_".join([p.lower() for p in parts])
            module = importlib.import_module(f"movens_live.training.{trainer_name}")
            trainer_clazz = getattr(module, f"{snake_to_pascal(trainer_name)}Trainer")
        except Exception as e:
            raise ValueError(f"fail to import {trainer_name} from movens_live.training") from e
        return trainer_clazz(cfg, device)

    @property
    def train_cfg(self) -> TrainConfig:
        return self.cfg.train

    @property
    def log_cfg(self) -> LoggingConfig:
        return self.cfg.log

    @property
    def data_cfg(self) -> DataConfig:
        return self.cfg.data

    def get_fsdp_plugin(self) -> accelerate.utils.FullyShardedDataParallelPlugin | None: ...

    def create_datasets(self) -> tuple[Dataset, Dataset | None]: ...

    def create_dataloaders(
        self, train_dataset, val_dataset
    ) -> tuple[DataLoader, DataLoader | None]: ...

    def create_optimizer(self):
        optimizer_kwargs = dict(self.cfg.train.lr_scheduler_kwargs)
        if self.cfg.train.optimizer_foreach is not None:
            optimizer_kwargs["foreach"] = self.cfg.train.optimizer_foreach
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg.train.learning_rate, **optimizer_kwargs
        )

    def create_scheduler(
        self, num_training_steps: int | None = None, optimizer: Optimizer | None = None
    ):
        if num_training_steps is None:
            num_training_steps = self.max_training_steps
        if (
            self.accelerator.state.deepspeed_plugin is None
            or "scheduler" not in self.accelerator.state.deepspeed_plugin.deepspeed_config
        ):
            self.lr_scheduler = get_scheduler(
                name=self.cfg.train.lr_scheduler_type,
                optimizer=optimizer if optimizer is not None else self.optimizer,
                num_warmup_steps=self.num_warmup_steps * self.world_size,
                num_training_steps=num_training_steps * self.world_size,
                scheduler_specific_kwargs=self.cfg.train.scheduler_specific_kwargs,
            )
        else:
            self.lr_scheduler = accelerate.utils.DummyScheduler(
                optimizer,
                total_num_steps=self.max_training_steps,
                warmup_num_steps=self.num_warmup_steps,
            )
        return self.lr_scheduler

    def log(self, metrics: dict[str, Any], start_time: Optional[float] = None) -> None:
        wandb_dict = copy(metrics)
        for k, v in list(wandb_dict.items()):
            if isinstance(v, torch.Tensor) or isinstance(v, np.ndarray):
                wandb_dict[k] = v.item()
        self.accelerator.log(wandb_dict, step=self.global_step)

    def create_optimizer_and_scheduler(self, num_training_steps: int | None = None):
        optimizer = self.create_optimizer()
        self.create_scheduler(num_training_steps=num_training_steps, optimizer=optimizer)

    def compute_loss(self, batch) -> dict: ...

    def training_step(
        self, batch: dict[str, Union[torch.Tensor, Any]]
    ) -> tuple[bool, dict[str, Any]]: ...

    def prediction_step(
        self,
        model: nn.Module,
        inputs: dict[str, Union[torch.Tensor, Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[list[str]] = None,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]: ...

    def evaluate(self) -> dict[str, float] | None: ...

    def predict(
        self,
        test_dataset: Dataset,
        ignore_keys: Optional[list[str]] = None,
        metric_key_prefix: str = "test",
    ) -> PredictionOutput: ...

    @property
    def world_size(self) -> int:
        return overwatch.world_size()

    @property
    def device_train_batch_size(self) -> int:
        return self.cfg.train.train_batch_size

    @property
    def gradient_accumulation_steps(self) -> int:
        return self.cfg.train.gradient_accumulation_steps

    @property
    def global_train_batch_size(self) -> int:
        return self.device_train_batch_size * self.world_size * self.gradient_accumulation_steps

    @property
    def len_train_dataset(self) -> int:
        if hasattr(self, "_len_train_dataset") and self._len_train_dataset:
            return self._len_train_dataset
        return len(self.train_dataset)

    @len_train_dataset.setter
    def len_train_dataset(self, length: int):
        self._len_train_dataset = length

    @property
    def len_val_dataset(self) -> int:
        if hasattr(self, "_len_train_dataset") and self._len_val_dataset:
            return self._len_val_dataset
        if isinstance(self.val_dataset, dict):
            return sum((len(dataset) for dataset in self.val_dataset.values()))
        return len(self.val_dataset)

    @len_val_dataset.setter
    def len_val_dataset(self, length: int):
        self._len_val_dataset = length

    @property
    def len_train_dataloader(self) -> int:
        total = self.len_train_dataset / (self.device_train_batch_size * self.world_size)
        if hasattr(self, "train_dataloader_drop_last") and self.train_dataloader_drop_last:
            return math.floor(total)
        else:
            return math.ceil(total)

    @property
    def len_val_dataloader(self) -> int:
        if not hasattr(self, "val_dataloader") or self.val_dataloader is None:
            return 0
        if isinstance(self.val_dataloader, dict):
            return sum((len(dataloader) for dataloader in self.val_dataloader.values()))
        total = self.len_val_dataset / (self.device_train_batch_size * self.world_size)
        if hasattr(self, "val_dataloader_drop_last") and self.val_dataloader_drop_last:
            return math.floor(total)
        else:
            return math.ceil(total)

    @property
    def num_steps_per_epoch(self) -> int:
        return max(self.len_train_dataloader // self.gradient_accumulation_steps, 1)

    @property
    def max_training_steps(self) -> int:
        if self.cfg.train.max_training_steps is not None:
            return self.cfg.train.max_training_steps
        else:
            assert self.cfg.train.num_train_epochs is not None
            return self.num_steps_per_epoch * self.world_size * self.cfg.train.num_train_epochs

    @property
    def max_training_epochs(self) -> int:
        return math.ceil(self.max_training_steps / self.num_steps_per_epoch)

    @property
    def num_warmup_steps(self) -> int:
        warmup_steps = (
            self.cfg.train.warmup_steps
            if self.cfg.train.warmup_steps is not None
            else math.ceil(self.max_training_steps * self.cfg.train.warmup_ratio)
        )
        return warmup_steps

    @property
    @abstractmethod
    def task_run_name(self) -> str:
        pass

    @property
    def run_name(self) -> str:
        run_name = f"{self.cfg.exp}{self.task_run_name}.b{self.global_train_batch_size}.gpus{overwatch.world_size()}"
        run_name = f"{run_name}.{self.timestamp}"
        if self.cfg.debug:
            run_name = f"debug-{run_name}"
        return run_name

    @property
    def project_dir(self) -> str:
        return os.path.join(self.cfg.train.output_dir, self.cfg.train.name, self.run_name)

    def next_epoch(self, epoch):
        if hasattr(self, "train_sampler") and self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch)

    @abstractmethod
    def init_models(self):
        pass

    def set_train(self):
        self.model.train()

    def set_eval(self):
        self.model.eval()

    def step(self, batch_input, global_step, local_step) -> tuple[bool, dict[str, Any]]:
        self.local_step = local_step
        self.global_step = global_step
        sync_gradients, losses = self.training_step(batch_input)
        return (sync_gradients, losses)

    @abstractmethod
    def prepare(self, accelerator: Accelerator) -> DataLoader:
        self.optimizer, self.lr_scheduler = accelerator.prepare(self.optimizer, self.lr_scheduler)
        self.train_dataloader = accelerator.prepare(self.train_dataloader)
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
        val_dataloader = getattr(self, "val_dataloader", None)
        if val_dataloader is not None:
            self.val_dataloader = accelerator.prepare(self.val_dataloader)
        self.accelerator = accelerator
        return self.train_dataloader

    def save_checkpoint(self, global_step: int) -> str | None:
        save_dir = Path(self.project_dir) / "checkpoints"
        save_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = save_dir / f"ckpt_{global_step}"
        temporary = save_dir / f".ckpt_{global_step}.tmp"
        if self.accelerator.is_main_process and temporary.exists():
            shutil.rmtree(temporary)
        self.accelerator.wait_for_everyone()
        self.accelerator.save_state(str(temporary))
        self.accelerator.wait_for_everyone()
        self._prepare_checkpoint_for_publish(str(temporary), global_step)
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            mark_complete(temporary, global_step)
            _atomic_publish_checkpoint_directory(
                str(temporary), str(ckpt_dir), global_step=global_step
            )
            max_keep = int(os.environ.get("MOVENS_MAX_CHECKPOINTS_TO_KEEP", "0"))
            if max_keep <= 0:
                max_keep = self.train_cfg.max_checkpoints_to_keep or 2
            prune_checkpoints(save_dir, keep=max_keep)
            self._start_checkpoint_mirror()
        self.accelerator.wait_for_everyone()
        return str(ckpt_dir)

    def _prepare_checkpoint_for_publish(self, checkpoint_dir: str, global_step: int) -> None:
        del checkpoint_dir, global_step

    def _start_checkpoint_mirror(self) -> None:
        try:
            start_checkpoint_mirror(self.project_dir, self.cfg.train.output_dir)
        except Exception as error:
            overwatch.warning(f"Checkpoint is safe locally; could not start mirror: {error}")

    def save_best_checkpoint(self, eval_metrics: dict[str, float], global_step: int) -> str | None:
        metric_name = "loss"
        if metric_name not in eval_metrics:
            return None
        save_dir = os.path.join(self.project_dir, "checkpoints")
        os.makedirs(save_dir, exist_ok=True)
        best_info_path = os.path.join(save_dir, "best_eval_metric.json")
        best_ckpt_dir = os.path.join(save_dir, "best_ckpt")
        tmp_ckpt_dir = os.path.join(save_dir, f"best_ckpt_tmp_{global_step}")
        metric_value = float(eval_metrics[metric_name])
        min_relative_delta = float(
            getattr(self.train_cfg, "best_checkpoint_min_relative_delta", 0.0)
        )
        best_metric = float("inf")
        if os.path.exists(best_info_path):
            try:
                with open(best_info_path, "r") as f:
                    best_info = json.load(f)
                best_metric = float(best_info.get("metric_value", best_metric))
            except Exception as e:
                overwatch.warning(f"Failed to read best eval metric from {best_info_path}: {e}")
        improved, required_improvement = _is_meaningful_eval_improvement(
            metric_value, best_metric, min_relative_delta
        )
        if not improved:
            return None
        if self.accelerator.is_main_process and os.path.exists(tmp_ckpt_dir):
            shutil.rmtree(tmp_ckpt_dir)
        self.accelerator.wait_for_everyone()
        self.accelerator.save_state(tmp_ckpt_dir)
        self.accelerator.wait_for_everyone()
        self._prepare_best_checkpoint_for_publish(tmp_ckpt_dir, global_step)
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            best_info = {
                "metric_name": metric_name,
                "metric_value": metric_value,
                "min_relative_delta": min_relative_delta,
                "required_improvement": required_improvement,
                "global_step": global_step,
                "checkpoint_dir": best_ckpt_dir,
            }
            atomic_json(Path(tmp_ckpt_dir) / "best_eval_metric.json", best_info)
            mark_complete(tmp_ckpt_dir, global_step)
            _atomic_publish_checkpoint_directory(
                tmp_ckpt_dir, best_ckpt_dir, global_step=global_step
            )
            atomic_json(best_info_path, best_info)
            self._start_checkpoint_mirror()
            overwatch.info(
                f"Saved best checkpoint: {best_ckpt_dir} ({metric_name}={metric_value:.6f}, previous_best={best_metric:.6f})"
            )
        self.accelerator.wait_for_everyone()
        return best_ckpt_dir

    def _prepare_best_checkpoint_for_publish(self, checkpoint_dir: str, global_step: int) -> None:
        del checkpoint_dir, global_step

    def resume_from_checkpoint(self) -> tuple[int, Optional[str]]:
        if self.cfg.train.resume_from_checkpoint is None:
            return (0, None)
        resume_path = self.cfg.train.resume_from_checkpoint
        best_info_path = None
        if os.path.exists(os.path.join(resume_path, "model.safetensors")):
            load_path = resume_path
            path = os.path.basename(load_path)
            best_info_path = os.path.join(os.path.dirname(load_path), "best_eval_metric.json")
        elif os.path.exists(os.path.join(resume_path, "checkpoints")):
            checkpoint_dir = os.path.join(resume_path, "checkpoints")
            best_path = os.path.join(checkpoint_dir, "best_ckpt")
            best_info_path = os.path.join(checkpoint_dir, "best_eval_metric.json")
            if os.path.exists(best_path):
                path = "best_ckpt"
                load_path = best_path
            else:
                dirs = os.listdir(checkpoint_dir)
                dirs = [d for d in dirs if re.match("^ckpt_\\d+$", d)]
                dirs = sorted(dirs, key=lambda x: int(x.split("_")[1]))
                path = dirs[-1] if len(dirs) > 0 else None
                load_path = os.path.join(checkpoint_dir, path) if path is not None else None
        else:
            path = None
            load_path = None
        if path is None:
            overwatch.critical(
                f"Checkpoint '{self.cfg.train.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            self.cfg.train.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            overwatch.info(f"Resuming from checkpoint {load_path}")
            if self.cfg.train.resume_load_full_state:
                self.accelerator.load_state(load_path)
                overwatch.info(f"Loaded full training state from {load_path}")
            else:
                from safetensors.torch import load_file

                model_path = os.path.join(load_path, "model.safetensors")
                state_dict = load_file(model_path, device="cpu")
                is_movens_delta = os.path.isfile(
                    os.path.join(load_path, "movens_fused_delta_manifest.json")
                )
                self.accelerator.unwrap_model(self.model).load_state_dict(
                    state_dict, strict=not is_movens_delta
                )
                overwatch.info(f"Loaded model weights from {model_path}")
            internal_best_info = os.path.join(load_path, "best_eval_metric.json")
            if path == "best_ckpt" and os.path.exists(internal_best_info):
                best_info_path = internal_best_info
            if (
                path == "best_ckpt"
                and best_info_path is not None
                and os.path.exists(best_info_path)
            ):
                with open(best_info_path, "r") as f:
                    best_info = json.load(f)
                initial_global_step = int(best_info["global_step"])
            else:
                initial_global_step = int(path.split("_")[1])
        return (initial_global_step, load_path)

    @property
    def lr(self):
        return self.get_lr()

    def get_lr(self):
        return self.lr_scheduler.get_last_lr()[0]

    def get_total_grad_norm(self, params=None, norm_type=2):
        if "DeepSpeedEngine" in self.model.__class__.__name__:
            grad_norm = self.model.get_global_grad_norm()
            return grad_norm
        else:
            if params is None:
                params = self.model.parameters()
            params = list(params)
            use_foreach = os.environ.get("MOVENS_FOREACH_GRAD_NORM", "0").strip().lower() in {
                "1",
                "true",
                "yes",
                "y",
                "on",
            }
            if use_foreach:
                grads = [p.grad.detach() for p in params if p.grad is not None]
                if not grads:
                    return 0.0
                grouped_grads = {}
                for grad in grads:
                    grouped_grads.setdefault((grad.device, grad.dtype), []).append(grad)
                parameter_norms = []
                for grouped in grouped_grads.values():
                    if any((grad.is_sparse for grad in grouped)):
                        parameter_norms.extend(
                            (torch.linalg.vector_norm(grad, norm_type) for grad in grouped)
                        )
                    else:
                        parameter_norms.extend(torch._foreach_norm(grouped, norm_type))
                first_device = grads[0].device
                return torch.linalg.vector_norm(
                    torch.stack([norm.float().to(first_device) for norm in parameter_norms]),
                    norm_type,
                ).item()
            total_norm = 0.0
            for p in params:
                if p.grad is not None:
                    param_norm = p.grad.data.norm(norm_type)
                    total_norm += param_norm.item() ** norm_type
            total_norm = total_norm ** (1.0 / norm_type)
            return total_norm

    def unwrap_model(self):
        model = self.accelerator.unwrap_model(self.model)
        from diffusers.utils.torch_utils import is_compiled_module

        model = model._orig_mod if is_compiled_module(model) else model
        return model

    def finalize(self): ...
