from __future__ import annotations
import torch
from torch import nn


class BranchLoRALinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, 16, bias=False, dtype=torch.float32)
        self.up = nn.Linear(16, base.out_features, bias=False, dtype=torch.float32)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        try:
            y = self.base(x)
            return y + self.up(self.down(x.float())).to(y.dtype)
        except RuntimeError as error:
            error.movens_tensor_context = dict(
                shape=list(x.shape),
                stride=list(x.stride()),
                dtype=str(x.dtype),
                device=str(x.device),
                in_features=self.base.in_features,
                out_features=self.base.out_features,
            )
            raise


class SpeechBranch(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from transformers import Qwen2_5OmniThinkerForConditionalGeneration

        qwen = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            cfg.model_name_or_path, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
        )
        qwen.audio_tower = None
        qwen.visual = None
        qwen.gradient_checkpointing_disable()
        qwen.requires_grad_(False)
        if len(qwen.model.layers) < 8:
            raise ValueError("Online QA requires at least eight Qwen layers")
        for layer in qwen.model.layers[-8:]:
            for name, projections in (
                ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
                ("mlp", ("gate_proj", "up_proj", "down_proj")),
            ):
                module = getattr(layer, name)
                for projection in projections:
                    setattr(module, projection, BranchLoRALinear(getattr(module, projection)))
        self.vlm_model = qwen
        self.av_context_limit = 24576
        self.memory_seconds = float(cfg.qwen_memory_window_seconds)
        self.eval()

    @property
    def delta_keys(self):
        return {name for name in self.state_dict() if name.endswith((".down.weight", ".up.weight"))}

    @property
    def reply_head(self):
        return self.vlm_model.model.norm

    @property
    def device(self):
        return self.vlm_model.model.embed_tokens.weight.device

    def train(self, mode=True):
        return super().train(False)

    def encode(self, cache, packets, active, *, prepared=None):
        from movens_live.models.causal_av import encode_av

        return encode_av(
            self.vlm_model,
            cache,
            packets,
            active,
            memory_seconds=self.memory_seconds,
            context_limit=self.av_context_limit,
            prepared=prepared,
        )[-1]

    def qa_loss(self, cache, targets):
        from movens_live.models.movens import MovensLive

        return MovensLive.qa_loss(self, cache, targets)

    def free_answer(self, cache, row=0, max_tokens=48):
        from movens_live.models.movens import MovensLive

        return MovensLive.free_answer(self, cache, row, max_tokens)
