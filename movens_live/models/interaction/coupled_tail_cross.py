from __future__ import annotations
from functools import wraps
from types import MethodType
import torch
from torch import nn
from torch.nn import functional as F
from .coupled_joint import CoupledJointRuntime, _Pair
from movens_live.models import causal_av
from movens_live.models.motion_branch import QwenStreamingKVCache
from movens_live.models.speech_branch import SpeechBranch


class GatedCausalTailCross(nn.Module):
    def __init__(self, query_dim, memory_dim, *, bridge_dim=256, heads=8):
        super().__init__()
        if bridge_dim <= 0 or heads <= 0 or bridge_dim % heads:
            raise ValueError("bridge_dim must be positive and divisible by heads")
        self.heads, self.head_dim = (heads, bridge_dim // heads)
        self.q = nn.Linear(query_dim, bridge_dim, bias=False)
        self.k = nn.Linear(memory_dim, bridge_dim, bias=False)
        self.v = nn.Linear(memory_dim, bridge_dim, bias=False)
        self.out = nn.Linear(bridge_dim, query_dim, bias=False)
        self.gate = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(self, query, memory, current_mask, indices):
        if query.ndim != 3 or query.shape[:2] != current_mask.shape:
            raise ValueError("Cross query/mask geometry differs")
        if memory.shape[:2] != query.shape[:2] or memory.ndim != 3:
            raise ValueError("Cross requires aligned current-packet donor tokens")
        width = query.shape[1]
        if (
            indices.ndim != 1
            or indices.numel() == 0
            or indices.min() < 0
            or (indices.max() >= width)
        ):
            raise ValueError("Cross donor indices must select existing current tokens")
        memory = memory.detach().index_select(1, indices)
        query_input = F.layer_norm(query.float(), (query.shape[-1],))
        donor_input = F.layer_norm(memory.float(), (memory.shape[-1],))

        def split(x):
            return x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)

        q = split(self.q(query_input.to(self.q.weight.dtype)))
        k = split(self.k(donor_input.to(self.k.weight.dtype)))
        v = split(self.v(donor_input.to(self.v.weight.dtype)))
        visible = (
            current_mask.bool().index_select(1, indices)[:, None, :]
            & (indices[None, :] <= torch.arange(width, device=query.device)[:, None])[None]
        )
        scores = q.float() @ k.float().transpose(-2, -1) / self.head_dim**0.5
        scores = scores.masked_fill(~visible[:, None], torch.finfo(scores.dtype).min)
        attention = scores.softmax(-1)
        message = (attention.to(v.dtype) @ v).transpose(1, 2).reshape(query.shape[0], width, -1)
        message = self.out(message.to(self.out.weight.dtype))
        valid = current_mask.bool() & visible.any(-1)
        message = message * valid[..., None].to(message.dtype)
        return query + (self.gate.tanh() * message).to(query.dtype)


class TailCrossQaBranch(SpeechBranch):
    @property
    def delta_keys(self):
        return super().delta_keys | {
            "tail_cross_qa." + key for key in self.tail_cross_qa.state_dict()
        }


def audit_tail_cross_optimizer(model, optimizer):
    body_ids = {id(p) for p in model.tail_cross_body.parameters()}
    qa_ids = {id(p) for p in model.qa_model.tail_cross_qa.parameters()}
    actual_body, actual_qa, all_ids = (set(), set(), [])
    for group in optimizer.param_groups:
        ids = {id(p) for p in group["params"]}
        (actual_qa if group.get("group_name") == "speech_qa" else actual_body).update(ids)
        all_ids.extend((id(p) for p in group["params"]))
    if len(all_ids) != len(set(all_ids)):
        raise RuntimeError("Duplicate optimizer parameters in tail cross")
    if not qa_ids <= actual_qa or qa_ids & actual_body:
        raise RuntimeError("All QA tail cross parameters must belong only to speech_qa")
    if not body_ids <= actual_body or body_ids & actual_qa:
        raise RuntimeError("All body tail cross parameters must belong only to body groups")
    if not all(
        (
            p.requires_grad
            for bridge in (model.tail_cross_body, model.qa_model.tail_cross_qa)
            for p in bridge.parameters()
        )
    ):
        raise RuntimeError("Training configuration froze registered cross parameters")


class CoupledTailCrossRuntime(CoupledJointRuntime):
    def __init__(self, model, layer_index, max_cross_tokens):
        super().__init__(model, layer_index, max_cross_tokens)
        self._counts.pop("joint_softmax_calls")
        self._counts["cross_softmax_calls"] = 0

    @property
    def stats(self):
        model = self._model_ref()
        return {
            **self._counts,
            "coupling_level": "internal_tail_cross_attention",
            "cross_layer_index": self.layer_index,
            "independent_cross_softmax": True,
            "single_softmax_over_own_and_cross": False,
            "cross_scope": "current_packet_causal_post_self_hidden",
            "max_cross_tokens": self.max_cross_tokens,
            "donor_stop_gradient": True,
            "answer_writes_av": False,
            "native_self_backend_unchanged": True,
            "body_gate": float(model.tail_cross_body.gate.detach()),
            "qa_gate": float(model.qa_model.tail_cross_qa.gate.detach()),
            "resident_cross_history_banks": 0,
        }

    def enable(self, model=None, *, optimizer=None, prepared=False):
        model = self._model_ref() if model is None else model
        if model is not self._model_ref() or not prepared or self.enabled:
            raise RuntimeError("Enable once, after prepare, on the registered unwrapped model")
        for name in (
            "_coupled_joint_runtime",
            "_coupled_cross_runtime",
            "_shared_av_runtime",
            "_coupled_tail_cross_runtime",
        ):
            if getattr(causal_av, name, None) is not None:
                raise RuntimeError("Another AV architecture dispatcher is installed")
        if optimizer is not None:
            audit_tail_cross_optimizer(model, optimizer)
        body, qa = (model.vlm_model.model, model.qa_model.vlm_model.model)
        if body.embed_tokens.weight.device != qa.embed_tokens.weight.device:
            raise RuntimeError("Paired cross requires both Qwens on the same device")
        for text, bridge in ((body, model.tail_cross_body), (qa, model.qa_model.tail_cross_qa)):
            if any(
                (
                    p.device != text.embed_tokens.weight.device or p.dtype != torch.float32
                    for p in bridge.parameters()
                )
            ):
                raise RuntimeError("Cross parameters must remain FP32 on their receiving device")
            if (
                text.gradient_checkpointing
                or text.config.output_attentions
                or text.config.output_hidden_states
            ):
                raise RuntimeError(
                    "Cross requires cache-enabled non-checkpointed ordinary AV forwards"
                )
            if text.config.attention_dropout or getattr(text, "has_sliding_layers", False):
                raise RuntimeError("Cross supports deterministic full-attention Qwen only")
        self._original_encode = causal_av.encode_av
        self._original_body_forward, self._original_qa_forward = (body.forward, qa.forward)
        self._original_body_layer = body.layers[self.layer_index].forward
        self._original_qa_layer = qa.layers[self.layer_index].forward
        original_condition = model._encode_qwen_stream_input

        @wraps(original_condition)
        def condition(_model, **kwargs):
            if _model.speech_packets is None:
                return original_condition(**kwargs)
            if self._pair is not None:
                raise RuntimeError("Nested/concurrent paired AV encoding is forbidden")
            cache = kwargs["cache"]
            private = cache.qa_cache or QwenStreamingKVCache.empty(cache.source_ids)
            if (cache.source_ids, cache.logical_window_counts, cache.slot_rebind_count) != (
                private.source_ids,
                private.logical_window_counts,
                private.slot_rebind_count,
            ):
                raise RuntimeError("Cross body/QA source incarnation or AV clock differs")
            pair = self._pair = _Pair(
                cache,
                private,
                cache.qa_cache is None,
                torch.is_grad_enabled(),
                torch.is_grad_enabled()
                and _model.training
                and any(getattr(_model, "speech_answer_targets", ()) or ()),
            )
            try:
                result = original_condition(**kwargs)
                if pair.phase != "consumed":
                    raise RuntimeError("Formal body/QA pair was not completely consumed")
                self._counts["paired_windows"] += 1
                return result
            finally:
                self._pair = None

        self._patch(model, "_encode_qwen_stream_input", MethodType(condition, model))
        self._patch(body, "forward", self._body_forward)
        self._patch(qa, "forward", self._qa_forward)
        self._patch(body.layers[self.layer_index], "forward", self._body_layer)
        self._patch(qa.layers[self.layer_index], "forward", self._qa_layer)
        self._dispatch = self._encode_av
        causal_av.encode_av = self._dispatch
        causal_av._coupled_joint_runtime = self
        causal_av._coupled_tail_cross_runtime = self
        self.enabled = True
        return self

    def _joint_layers(self, body_hidden, body_kwargs, pair):
        model = self._model_ref()
        body_layer = model.vlm_model.model.layers[self.layer_index]
        qa_layer = model.qa_model.vlm_model.model.layers[self.layer_index]
        mask = pair.prepared.mask
        width = mask.shape[1]
        if body_hidden.shape != pair.qa_layer_input.shape or body_hidden.shape[:2] != mask.shape:
            raise RuntimeError("Cross current-packet hidden geometry differs")
        delta = torch.tensor(
            [
                a - b
                for a, b in zip(
                    pair.body_cache.av_next_positions or (0,) * mask.shape[0],
                    pair.qa_cache.av_next_positions or (0,) * mask.shape[0],
                )
            ],
            device=body_hidden.device,
        )[None, :, None]
        mismatch = pair.body_args["position_ids"] - pair.qa_args["position_ids"] - delta
        if torch.any(mismatch.masked_select(mask.bool()[None].expand_as(mismatch)) != 0):
            raise RuntimeError("Current-packet relative multimodal geometry differs")
        for arguments in (pair.body_args, pair.qa_args):
            if not torch.equal(arguments["attention_mask"][:, -width:], mask):
                raise RuntimeError("Current-packet source/padding masks differ")
        if body_kwargs["past_key_values"] is pair.qa_layer_kwargs["past_key_values"]:
            raise RuntimeError("Mutable AV cache containers must never be shared")

        def self_residual(layer, hidden, kwargs):
            native, _ = layer.self_attn(hidden_states=layer.input_layernorm(hidden), **kwargs)
            return hidden + native

        with torch.set_grad_enabled(pair.body_grad):
            body_self = self_residual(body_layer, body_hidden, body_kwargs)
        with torch.set_grad_enabled(pair.qa_grad):
            qa_self = self_residual(qa_layer, pair.qa_layer_input, pair.qa_layer_kwargs)
        count = min(width, self.max_cross_tokens)
        indices = torch.arange(count, device=body_hidden.device) * width // count
        with torch.set_grad_enabled(pair.body_grad):
            body_cross = model.tail_cross_body(body_self, qa_self, mask, indices)
            body_output = (
                body_cross + body_layer.mlp(body_layer.post_attention_layernorm(body_cross)),
            )
        with torch.set_grad_enabled(pair.qa_grad):
            qa_cross = model.qa_model.tail_cross_qa(qa_self, body_self, mask, indices)
            qa_output = (qa_cross + qa_layer.mlp(qa_layer.post_attention_layernorm(qa_cross)),)
        self._counts["cross_softmax_calls"] += 2
        self._counts["current_cross_tokens_total"] += 2 * count
        return (body_output, qa_output)

    def close(self):
        super().close()
        if getattr(causal_av, "_coupled_tail_cross_runtime", None) is self:
            del causal_av._coupled_tail_cross_runtime


def register_coupled_tail_cross(
    model, *, layer_index=34, bridge_dim=256, heads=8, max_cross_tokens=32, seed=941
):
    qa = getattr(model, "qa_model", None)
    if type(qa) is not SpeechBranch:
        raise TypeError("Register tail cross on the unmodified formal SpeechBranch")
    if hasattr(model, "tail_cross_body") or hasattr(qa, "tail_cross_qa"):
        raise RuntimeError("Tail cross already registered")
    body, reader = (model.vlm_model.model, qa.vlm_model.model)
    if (
        len(body.layers) != len(reader.layers)
        or not len(body.layers) - 8 <= layer_index < len(body.layers) - 1
    ):
        raise ValueError("Cross must be in the trainable tail and before the final layer")
    if max_cross_tokens < 1:
        raise ValueError("Sparse cross bank must contain at least one current token")
    if {id(p) for p in model.vlm_model.parameters()} & {id(p) for p in qa.vlm_model.parameters()}:
        raise ValueError("Tail cross requires independent Qwen backbones")
    body_dim, qa_dim = (body.embed_tokens.weight.shape[1], reader.embed_tokens.weight.shape[1])
    if body_dim != qa_dim:
        raise ValueError("Paired executor requires matching Qwen hidden widths")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        left = GatedCausalTailCross(body_dim, qa_dim, bridge_dim=bridge_dim, heads=heads)
        right = GatedCausalTailCross(qa_dim, body_dim, bridge_dim=bridge_dim, heads=heads)
    model.tail_cross_body = left.to(device=body.embed_tokens.weight.device)
    qa.tail_cross_qa = right.to(device=reader.embed_tokens.weight.device)
    qa.__class__ = TailCrossQaBranch
    return CoupledTailCrossRuntime(model, layer_index, max_cross_tokens)
