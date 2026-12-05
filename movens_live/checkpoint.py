from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
from diffusers import FlowMatchEulerDiscreteScheduler

from .config.io import load_config
from .models.movens import MovensLive
from .models.interaction.runtime import ArchitectureSpec, ArchitectureRuntime
from .models.interaction.control_tokens import install_token_rows, enable_packet_write


def load_model(checkpoint, *, device="cuda:0", config=None, backbone=None):
    checkpoint = Path(checkpoint)
    config = config or load_config(checkpoint / "config.json")
    backbone = backbone or config.model.model_name_or_path
    config.model.model_name_or_path = str(backbone)
    qwen = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        backbone, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    )
    qwen.config.use_cache = True
    qwen.gradient_checkpointing_disable()
    model = MovensLive(config.model, qwen)
    model.vlm_processor = Qwen2_5OmniProcessor.from_pretrained(backbone)
    install_token_rows(model, arm="C")
    architecture = ArchitectureRuntime(model, ArchitectureSpec())
    layers = model.vlm_model.model.layers
    for layer in layers[-config.model.streaming_qwen_trainable_last_layers :]:
        layer.float()
    model.vlm_model.model.norm.float()
    load_delta(model, checkpoint)
    model.device = torch.device(device)
    model.to(model.device).eval().requires_grad_(False)
    architecture.install(prepared=True)
    enable_packet_write(model)
    architecture.serialize_inference_dispatch()
    model.noise_scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)
    return model


def load_delta(model, checkpoint):
    checkpoint = Path(checkpoint)
    layers = model.vlm_model.model.layers
    state = load_file(str(checkpoint / "model.safetensors"))
    speech_keys = {"qa_model." + key for key in model.qa_model.delta_keys}
    expected = {
        key
        for key in model.state_dict()
        if key in speech_keys
        or (
            not key.startswith("qa_model.")
            and (
                not key.startswith("vlm_model.")
                or any(
                    key.startswith(f"vlm_model.model.layers.{i}.")
                    for i in range(len(layers) - 8, len(layers))
                )
                or key.startswith("vlm_model.model.norm.")
            )
        )
    }
    if state.keys() != expected:
        raise ValueError(
            f"Checkpoint tensors differ: missing={expected - state.keys()}, unexpected={state.keys() - expected}"
        )
    model.load_state_dict(state, strict=False)
