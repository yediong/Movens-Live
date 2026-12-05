from contextvars import ContextVar
import os
import types
import torch
from torch.nn import functional as F

AUDIO_NUMERICS_VERSION = "qwen25omni_audio_conv24_rows360_v1"
_ACTIVE = ContextVar("movens_stable_published_audio", default=False)


def audio_numerics_version():
    return (
        AUDIO_NUMERICS_VERSION
        if os.environ.get("MOVENS_STABLE_AUDIO_ENCODER", "1") == "1"
        else "legacy_dynamic_batch"
    )


def _linear(self, value):
    if not _ACTIVE.get():
        return F.linear(value, self.weight, self.bias)
    shape = value.shape
    outputs = []
    for block in value.reshape(-1, shape[-1]).split(360):
        count = block.shape[0]
        if count < 360:
            block = F.pad(block, (0, 0, 0, 360 - count))
        outputs.append(F.linear(block, self.weight, self.bias)[:count])
    output = torch.cat(outputs, dim=0)
    return output.reshape(*shape[:-1], output.shape[-1])


def _convolution(self, value):
    if not _ACTIVE.get():
        return self._conv_forward(value, self.weight, self.bias)
    outputs = []
    for block in value.split(24, dim=0):
        count = block.shape[0]
        if count < 24:
            block = F.pad(block, (0, 0, 0, 0, 0, 24 - count))
        outputs.append(self._conv_forward(block, self.weight, self.bias)[:count])
    return torch.cat(outputs, dim=0)


def _install(tower):
    if getattr(tower, "_movens_stable_audio_installed", False):
        return
    if any((p.requires_grad for p in tower.parameters())):
        raise ValueError("Stable published audio requires a frozen audio encoder")
    for layer in tower.layers:
        for module in layer.modules():
            if type(module) is torch.nn.Linear:
                module.forward = types.MethodType(_linear, module)
    for module in (tower.conv1, tower.conv2):
        if type(module) is not torch.nn.Conv1d:
            raise TypeError("Stable audio requires standard Qwen Conv1d layers")
        module.forward = types.MethodType(_convolution, module)
    tower._movens_stable_audio_installed = True


def get_published_audio_features(qwen, features, mask, *, feature_lengths=None):
    if (
        audio_numerics_version() == "legacy_dynamic_batch"
        or features.device.type != "cuda"
        or tuple(features.shape[1:]) != (128, 63)
    ):
        return qwen.get_audio_features(features, mask)
    if feature_lengths is None:
        feature_lengths = mask.sum(-1).detach().cpu().tolist()
    elif isinstance(feature_lengths, torch.Tensor):
        feature_lengths = feature_lengths.detach().cpu().tolist()
    if not feature_lengths or any((int(n) != 60 for n in feature_lengths)):
        return qwen.get_audio_features(features, mask)
    _install(qwen.audio_tower)
    token = _ACTIVE.set(True)
    try:
        return qwen.get_audio_features(features, mask)
    finally:
        _ACTIVE.reset(token)
