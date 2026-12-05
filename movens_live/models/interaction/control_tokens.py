from __future__ import annotations
import weakref
from types import MethodType
import torch
from torch import nn
from torch.nn import functional as F

TOKENS = ("<|listen|>", "<|motion|>", "<|idle|>")
SEMANTIC_ANCHORS = (" listening", " moving", " waiting")


class VocabularyOverlay(nn.Module):
    def __init__(self, base, rows, token_ids, *, output=False):
        super().__init__()
        self.base = base.requires_grad_(False)
        object.__setattr__(self, "_rows_ref", weakref.ref(rows))
        self.register_buffer(
            "state_ids", torch.tensor(token_ids, dtype=torch.long), persistent=False
        )
        self.output = output
        self.num_embeddings = base.weight.shape[0]
        self.embedding_dim = base.weight.shape[1]
        self.padding_idx = getattr(base, "padding_idx", None)

    @property
    def weight(self):
        return self.base.weight.index_copy(
            0,
            self.state_ids.to(self.base.weight.device),
            self._rows_ref().weight.to(self.base.weight),
        )

    @property
    def storage_weight(self):
        return self.base.weight

    def forward(self, x):
        rows = self._rows_ref().weight
        ids = self.state_ids.to(x.device)
        if self.output:
            logits = self.base(x)
            state = F.linear(x, rows.to(x.dtype))
            return logits.index_copy(-1, ids, state)
        result = self.base(x)
        for i in range(3):
            result = torch.where((x == ids[i])[..., None], rows[i].to(result.dtype), result)
        return result


class TokenReadout(nn.Module):
    def __init__(self, rows):
        super().__init__()
        object.__setattr__(self, "_rows_ref", weakref.ref(rows))

    def forward(self, hidden):
        return F.linear(hidden, self._rows_ref().weight.to(hidden.dtype))


def storage_weight(embedding):
    return (
        embedding.storage_weight if isinstance(embedding, VocabularyOverlay) else embedding.weight
    )


def _active_rows(values, batch_size):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().reshape(-1).tolist()
    if isinstance(values, (bool, int)):
        values = [bool(values)] * batch_size
    result = tuple((bool(value) for value in values))
    if len(result) != batch_size:
        raise RuntimeError("Control-token active rows do not match the source batch")
    return result


def install_token_rows(model, *, arm):
    if arm not in {"A", "B", "C"}:
        raise ValueError(arm)
    if (
        model.control_condition_train_mode != "hard"
        or model.control_condition_inference_mode != "hard"
    ):
        raise RuntimeError("Both arms require identical predicted hard conditioning")
    tokenizer = model.vlm_processor.tokenizer
    qwen = model.vlm_model
    before = len(tokenizer)
    for token in TOKENS:
        if token in tokenizer.get_vocab():
            raise RuntimeError("State spelling unexpectedly exists in the baseline tokenizer")
    tokenizer.add_special_tokens(
        {"additional_special_tokens": list(TOKENS)}, replace_additional_special_tokens=False
    )
    ids = tuple((tokenizer.convert_tokens_to_ids(token) for token in TOKENS))
    if len(set(ids)) != 3 or any(
        (tokenizer.encode(t, add_special_tokens=False) != [i] for t, i in zip(TOKENS, ids))
    ):
        raise RuntimeError("State token IDs must be unique atomic tokens")
    vocab = max(qwen.get_input_embeddings().weight.shape[0], len(tokenizer))
    base_input = qwen.get_input_embeddings()
    if arm == "C":
        anchor_ids = [tokenizer.encode(text, add_special_tokens=False) for text in SEMANTIC_ANCHORS]
        if any((not values for values in anchor_ids)):
            raise RuntimeError("Semantic state anchor unexpectedly tokenized to an empty sequence")
        anchors = torch.stack(
            [
                base_input.weight[torch.tensor(values, device=base_input.weight.device)]
                .float()
                .mean(0)
                for values in anchor_ids
            ]
        )
    else:
        anchors = None
    qwen.resize_token_embeddings(vocab, mean_resizing=False)
    qwen.get_input_embeddings().requires_grad_(False)
    qwen.get_output_embeddings().requires_grad_(False)
    rows = nn.Embedding(
        3,
        model.control_condition_embedding.embedding_dim,
        device=model.control_condition_embedding.weight.device,
        dtype=torch.float32,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(94117)
        initial = torch.randn(rows.weight.shape, dtype=torch.float32) * 0.02
    if anchors is not None:
        initial = anchors.cpu()
    with torch.no_grad():
        rows.weight.copy_(initial.to(rows.weight.device))
    model.control_condition_embedding = rows
    model.control_head = TokenReadout(rows)
    qwen.set_input_embeddings(VocabularyOverlay(qwen.get_input_embeddings(), rows, ids))
    qwen.set_output_embeddings(
        VocabularyOverlay(qwen.get_output_embeddings(), rows, ids, output=True)
    )
    model.control_token_arm = arm
    model.control_token_ids = ids
    model.control_token_append_trace = []
    if anchors is not None:
        model.register_buffer(
            "control_token_semantic_anchor", anchors.to(rows.weight.device), persistent=True
        )
        model.control_token_anchor_weight = 0.2
        original_build = model._build_control_condition

        def build_without_action_gradient(control_logits, *, mode=None):
            values = list(original_build(control_logits, mode=mode))
            values[3] = values[3].detach()
            return tuple(values)

        model._build_control_condition = build_without_action_gradient
    model.control_token_contract = dict(
        arm=arm,
        tokens=list(TOKENS),
        token_ids=list(ids),
        tokenizer_before=before,
        tokenizer_after=len(tokenizer),
        vocabulary_size=vocab,
        new_rows_trainable=rows.weight.numel(),
        old_vocabulary_frozen=True,
        old_head_removed=True,
        selection="predicted_argmax",
        semantic_anchor_phrases=list(SEMANTIC_ANCHORS) if anchors is not None else None,
        action_gradient_to_vocabulary_rows=anchors is None,
        semantic_anchor_weight=model.control_token_anchor_weight if anchors is not None else 0.0,
        state_write="deferred_shared_next_packet"
        if arm == "C"
        else "immediate_body_only"
        if arm == "B"
        else "none",
        qa_state_append=arm == "C",
        standalone_state_forward=arm == "B",
    )
    return model.control_token_contract


def append_predicted_state(model, condition, active):
    cache = condition.kv_cache
    b = len(cache.source_ids)
    if isinstance(active, torch.Tensor):
        flags = tuple((bool(v) for v in active.detach().cpu().reshape(-1).tolist()))
    elif isinstance(active, (bool, int)):
        flags = (bool(active),) * b
    else:
        flags = tuple((bool(v) for v in active))
    if len(flags) != b or not any(flags):
        raise RuntimeError("Invalid state append active rows")
    before = cache.token_count
    if cache.past_key_values.get_seq_length() != before:
        raise RuntimeError("Body KV/ledger mismatch before state append")
    selected = condition.control_logits.detach().argmax(-1)
    device = selected.device
    ids = torch.tensor(model.control_token_ids, device=device)[selected][:, None]
    mask = torch.tensor(flags, device=device, dtype=cache.attention_mask.dtype)[:, None]
    full_mask = torch.cat((cache.attention_mask, mask), -1)
    offsets = cache.av_next_positions
    if len(offsets) != b or cache.token_birth_windows is None:
        raise RuntimeError("State append requires native AV positions/birth ledger")
    positions = torch.tensor(offsets, device=device, dtype=torch.long)[None, :, None].expand(
        3, -1, -1
    )
    qa = cache.qa_cache
    qa_stamp = (
        None
        if qa is None
        else (qa.token_count, qa.past_key_values.get_seq_length(), qa.av_next_positions)
    )
    with torch.no_grad():
        result = model.vlm_model.model(
            input_ids=ids,
            attention_mask=full_mask,
            position_ids=positions,
            past_key_values=cache.past_key_values,
            cache_position=torch.tensor([before], device=device),
            use_cache=True,
            return_dict=True,
        )
    cache.past_key_values = result.past_key_values
    cache.attention_mask = full_mask
    cache.token_count = before + 1
    cache.logical_token_counts = tuple(
        (n + int(a) for n, a in zip(cache.resolved_logical_token_counts(), flags))
    )
    cache.av_next_positions = tuple((n + int(a) for n, a in zip(offsets, flags)))
    birth = torch.tensor(
        [n - 1 if a else -2 for n, a in zip(cache.logical_window_counts, flags)], device=device
    )[:, None]
    cache.token_birth_windows = torch.cat((cache.token_birth_windows, birth), -1)
    if cache.past_key_values.get_seq_length() != before + 1:
        raise RuntimeError("State write did not add exactly one KV column")
    if qa is not None and qa_stamp != (
        qa.token_count,
        qa.past_key_values.get_seq_length(),
        qa.av_next_positions,
    ):
        raise RuntimeError("Body state write mutated QA cache")
    return dict(
        before=before,
        after=cache.token_count,
        active=list(flags),
        qa_length=None if qa is None else qa.token_count,
    )


def enable_packet_write(model):
    original = model._encode_qwen_stream_input

    def encode(self, **kwargs):
        if self.speech_packets is None:
            raise RuntimeError(
                "A/B requires the validated native AV packet path, including audio-only packets"
            )
        cache = kwargs["cache"]
        active = _active_rows(kwargs["update_semantic_cache"], len(cache.source_ids))
        pending_ids = getattr(self, "control_token_pending_ids", ())
        pending_sources = getattr(self, "control_token_pending_sources", ())
        if len(pending_ids) != len(pending_sources):
            raise RuntimeError("Deferred state source/token ledgers have different sizes")
        pending_by_source = {
            source: token
            for source, token in zip(pending_sources, pending_ids)
            if source is not None and token is not None
        }
        deferred = tuple(
            (
                int(pending_by_source[source])
                if self.control_token_arm == "C"
                and is_active
                and (logical_count > 0)
                and (source in pending_by_source)
                else None
                for source, logical_count, is_active in zip(
                    cache.source_ids, cache.resolved_logical_token_counts(), active
                )
            )
        )
        if self.control_token_arm == "C":
            self.vlm_model._movens_pending_control_token_ids = deferred
        try:
            result = original(**kwargs)
        finally:
            if self.control_token_arm == "C":
                self.vlm_model._movens_pending_control_token_ids = None
        row = dict(
            before=cache.token_count,
            after=result.kv_cache.token_count,
            deferred_state_ids=list(deferred),
        )
        if self.control_token_arm == "B":
            row = append_predicted_state(self, result, kwargs["update_semantic_cache"])
        selected = result.control_logits.detach().argmax(-1)
        token_ids = torch.tensor(self.control_token_ids, device=selected.device)[selected]
        next_pending = []
        for index, (source, is_active) in enumerate(zip(cache.source_ids, active)):
            if is_active:
                next_pending.append(int(token_ids[index].item()))
            elif source in pending_by_source:
                next_pending.append(pending_by_source[source])
            else:
                next_pending.append(None)
        self.control_token_pending_sources = tuple(cache.source_ids)
        self.control_token_pending_ids = tuple(next_pending)
        self.control_token_last_kv = result.kv_cache.token_count
        self.control_token_last_ledger = (
            result.kv_cache.token_birth_windows.detach(),
            result.kv_cache.attention_mask.detach(),
        )
        return result

    model._encode_qwen_stream_input = MethodType(encode, model)
