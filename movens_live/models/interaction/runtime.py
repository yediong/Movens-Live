from __future__ import annotations
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import wraps
import json
from pathlib import Path
from types import MethodType
import torch
from .shared_prefix import SharedPrefixReplay
from .coupled_tail_cross import CoupledTailCrossRuntime, register_coupled_tail_cross

ARCH_KEY = "isolated_architecture"
FORMAT = "movens_live_v1"


@dataclass(frozen=True)
class ArchitectureSpec:
    prefix_layers: int = 28
    cross_layer: int = 34
    bridge_dim: int = 256
    heads: int = 8
    max_cross_tokens: int = 32
    bridge_seed: int = 941


def architecture_contract(spec):
    return {"format": "movens_live_v1", **asdict(spec)}


class PrefixCrossRuntime(CoupledTailCrossRuntime):
    def enable_with_prefix(self, prefix, *, optimizer=None, prepared=False):
        model = self._model_ref()
        self.prefix = SharedPrefixReplay(
            model.vlm_model.model,
            model.qa_model.vlm_model.model,
            prefix_layers=prefix,
            history_mode="lineage",
            alias_prefix=True,
        )
        try:
            super().enable(optimizer=optimizer, prepared=prepared)
            original_condition = model._encode_qwen_stream_input

            @wraps(original_condition)
            def paired(_model, **kwargs):
                with self.prefix.pair():
                    return original_condition(**kwargs)

            self._patch(model, "_encode_qwen_stream_input", MethodType(paired, model))
        except Exception:
            if self.enabled:
                super().close()
            self.prefix.close()
            raise
        return self

    @property
    def stats(self):
        return {
            **super().stats,
            "frozen_prefix_replay": dict(self.prefix.stats) if hasattr(self, "prefix") else {},
            "paired_execution_order": "body_prefix_then_qa_replay_then_paired_tail",
        }

    def _body_forward(self, *args, **kwargs):
        pair = self._pair
        if pair is None or pair.phase == "consumed":
            return self._original_body_forward(*args, **kwargs)
        if pair.phase != "body_entry" or args:
            raise RuntimeError("Unexpected shared-prefix body model entry")
        self._validate_model_args(kwargs)
        pair.body_args, pair.phase = (kwargs, "body_running")
        with self.prefix._packet.body():
            result = self._original_body_forward(**kwargs)
        if pair.phase != "qa_suffix" or pair.qa_encoded is None:
            raise RuntimeError("Body-first rendezvous did not finish the real QA branch")
        pair.phase = "body_return"
        return result

    def _body_layer(self, hidden, **kwargs):
        pair = self._pair
        if pair is None or pair.phase == "consumed":
            self._counts["text_layer_bypasses"] += 1
            return self._original_body_layer(hidden, **kwargs)
        if pair.phase != "body_running":
            raise RuntimeError("Body-first cross layer is out of order")
        pair.body_layer_input, pair.body_layer_kwargs = (hidden, kwargs)
        packet = self.prefix._packet
        if packet.role != "body":
            raise RuntimeError("Shared prefix body scope was lost")
        packet.body_cache = kwargs["past_key_values"]
        pair.phase = "qa_prefix"
        model = self._model_ref()
        model.qa_model.vlm_processor = model.vlm_processor
        packet.role = None
        try:
            with packet.qa(), torch.set_grad_enabled(pair.qa_grad):
                pair.qa_encoded = self._original_encode(
                    model.qa_model.vlm_model,
                    pair.qa_cache,
                    pair.packets,
                    pair.active,
                    memory_seconds=model.qa_model.memory_seconds,
                    context_limit=model.qa_model.av_context_limit,
                    prepared=pair.prepared,
                )
        finally:
            packet.role = "body"
        if pair.phase != "qa_suffix" or not hasattr(pair, "body_layer_output"):
            raise RuntimeError("QA did not finish the shared-prefix cross rendezvous")
        self._counts["qa_av_forwards"] += 1
        return pair.body_layer_output

    def _qa_layer(self, hidden, **kwargs):
        pair = self._pair
        if pair is None or pair.phase == "consumed":
            self._counts["text_layer_bypasses"] += 1
            return self._original_qa_layer(hidden, **kwargs)
        if pair.phase != "qa_prefix" or not hasattr(pair, "body_layer_input"):
            raise RuntimeError("QA has no same-packet body cross input")
        pair.qa_layer_input, pair.qa_layer_kwargs = (hidden, kwargs)
        body, qa = self._joint_layers(pair.body_layer_input, pair.body_layer_kwargs, pair)
        pair.body_layer_output = body
        pair.phase = "qa_suffix"
        return qa

    def close(self):
        super().close()
        if hasattr(self, "prefix"):
            self.prefix.close()


class ArchitectureRuntime:
    def __init__(self, model, spec):
        if hasattr(model, "_isolated_architecture_runtime"):
            raise RuntimeError("Architecture already registered")
        layers = model.vlm_model.model.layers
        if len(layers) != spec.prefix_layers + 8:
            raise ValueError(
                "Architecture manifest must match frozen-prefix plus exactly eight private tail layers"
            )
        self.model, self.spec = (model, spec)
        self.contract = architecture_contract(spec)
        self.operator = None
        self.installed = False
        self._inference_originals = []
        self.operator = register_coupled_tail_cross(
            model,
            layer_index=spec.cross_layer,
            bridge_dim=spec.bridge_dim,
            heads=spec.heads,
            max_cross_tokens=spec.max_cross_tokens,
            seed=spec.bridge_seed,
        )
        self.operator.__class__ = PrefixCrossRuntime
        model._isolated_architecture_runtime = self

    def install(self, *, optimizer=None, prepared=False):
        if self.installed or not prepared:
            raise RuntimeError("Install once after final prepare/device/dtype placement")
        trainable_before = {id(p) for p in self.model.parameters() if p.requires_grad}
        optimizer_before = (
            None
            if optimizer is None
            else [id(p) for g in optimizer.param_groups for p in g["params"]]
        )
        self.operator.enable_with_prefix(
            self.spec.prefix_layers, optimizer=optimizer, prepared=True
        )
        if {id(p) for p in self.model.parameters() if p.requires_grad} != trainable_before:
            raise RuntimeError(
                "Architecture install changed trainable parameters after optimizer creation"
            )
        if optimizer is not None:
            after = [id(p) for g in optimizer.param_groups for p in g["params"]]
            if (
                after != optimizer_before
                or len(after) != len(set(after))
                or set(after) != trainable_before
            ):
                raise RuntimeError("Architecture optimizer ownership mismatch")
        self.installed = True
        return self

    @property
    def stats(self):
        return dict(
            installed=self.installed,
            runtime={} if self.operator is None else dict(self.operator.stats),
        )

    def close(self):
        for target, name, original in reversed(self._inference_originals):
            setattr(target, name, original)
        self._inference_originals.clear()
        if self.operator is not None:
            self.operator.close()

    def serialize_inference_dispatch(self):
        from threading import RLock

        if not self.installed or self._inference_originals:
            raise RuntimeError(
                "Install inference dispatch guard exactly once after architecture install"
            )
        lock = RLock()
        for target, name in (
            (self.model, "_encode_qwen_stream_input"),
            (self.model.qa_model.vlm_model.model, "forward"),
        ):
            original = getattr(target, name)

            def guarded(*args, _original=original, **kwargs):
                with lock:
                    return _original(*args, **kwargs)

            self._inference_originals.append((target, name, original))
            setattr(target, name, wraps(original)(guarded))


@contextmanager
def trainer_architecture(spec):
    from movens_live.training.full_duplex import FullDuplexTrainer as Trainer

    originals = {
        name: getattr(Trainer, name)
        for name in (
            "init_models",
            "prepare",
            "_build_movens_checkpoint_contract",
            "resume_from_checkpoint",
            "log",
            "evaluate",
        )
    }
    runtimes = []

    def initialize(self):
        originals["init_models"](self)
        if int(getattr(self.train_cfg, "stage", 0)) != 0:
            raise ValueError("Architecture long training is stage 0 only")
        from .control_tokens import install_token_rows

        install_token_rows(self.model, arm="C")
        self._architecture = ArchitectureRuntime(self.model, spec)
        runtimes.append(self._architecture)
        if self.train_cfg.initial_checkpoint:
            from movens_live.checkpoint import load_delta

            load_delta(self.model, self.train_cfg.initial_checkpoint)

    def contract(self, *args, **kwargs):
        result = dict(originals["_build_movens_checkpoint_contract"](self, *args, **kwargs))
        result[ARCH_KEY] = self._architecture.contract
        return result

    def prepare(self, accelerator):
        if self.train_cfg.data_parallel in {"fsdp", "deepspeed"}:
            raise RuntimeError("Movens-Live training uses DDP")
        result = originals["prepare"](self, accelerator)
        model = accelerator.unwrap_model(self.model)
        if model is not self._architecture.model:
            raise RuntimeError("Unexpected model replacement during prepare")
        self._architecture.install(optimizer=self.optimizer, prepared=True)
        from .control_tokens import enable_packet_write

        enable_packet_write(model)
        if accelerator.is_main_process:
            project = Path(self.project_dir)
            project.mkdir(parents=True, exist_ok=True)
            (project / "architecture_manifest.json").write_text(
                json.dumps(self._architecture.contract, indent=2)
            )
            (project / "control_token_contract.json").write_text(
                json.dumps(model.control_token_contract, indent=2)
            )
            model.vlm_processor.tokenizer.save_pretrained(project / "control_tokenizer")
            parameters = {id(p): p for p in model.parameters()}
            (project / "architecture_parameters.json").write_text(
                json.dumps(
                    dict(
                        unique_parameters=sum((p.numel() for p in parameters.values())),
                        actual_trainable_parameters=sum(
                            (p.numel() for p in parameters.values() if p.requires_grad)
                        ),
                        note="Measured after bridge registration and alias; earlier formal init log predates bridge registration",
                    ),
                    indent=2,
                )
            )
            for tracker in accelerator.trackers:
                if tracker.name == "wandb":
                    tracker.run.config.update(
                        {ARCH_KEY: self._architecture.contract}, allow_val_change=False
                    )
        return result

    def resume(self):
        return originals["resume_from_checkpoint"](self)

    def log(self, metrics, start_time=None):
        model = self.accelerator.unwrap_model(self.model)
        anchor = getattr(model, "control_token_semantic_anchor", None)
        if anchor is not None:
            weight = model.control_condition_embedding.weight.float()
            target = anchor.float().to(weight.device)
            metrics = dict(metrics)
            metrics["train/control_token_anchor_cosine"] = float(
                torch.nn.functional.cosine_similarity(weight, target, dim=-1).mean().detach().cpu()
            )
            metrics["train/control_token_anchor_rmse"] = float(
                (weight - target).square().mean().sqrt().detach().cpu()
            )
        result = originals["log"](self, metrics, start_time=start_time)
        from .control_metrics import flush

        extra = flush(self, "train")
        if extra:
            self.accelerator.log(extra, step=self.global_step)
            if self.accelerator.is_main_process:
                from movens_live.runtime.local_metrics import append_metrics

                append_metrics(self.project_dir, self.global_step, extra)
        return result

    def evaluate(self):
        from .control_metrics import flush

        getattr(self, "_token_control_meters", {}).pop("eval", None)
        was_training = self.model.training
        self.model.eval()
        try:
            result = originals["evaluate"](self)
        finally:
            self.model.train(was_training)
        extra = flush(self, "eval")
        if extra:
            self.accelerator.log(extra, step=self.global_step)
            if self.accelerator.is_main_process:
                from movens_live.runtime.local_metrics import append_metrics

                append_metrics(self.project_dir, self.global_step, extra)
        if result is not None:
            result.update({k.split("/", 1)[1]: v for k, v in extra.items()})
        return result

    for name, method in {
        "init_models": initialize,
        "prepare": prepare,
        "_build_movens_checkpoint_contract": contract,
        "resume_from_checkpoint": resume,
        "log": log,
        "evaluate": evaluate,
    }.items():
        setattr(Trainer, name, method)
    try:
        yield
    finally:
        for runtime in reversed(runtimes):
            runtime.close()
        for name, method in originals.items():
            setattr(Trainer, name, method)
