from __future__ import annotations
import torch

AV_SYSTEM = "You are Qwen, a robot with a live camera and microphone. Camera frames and audio arrive in time order. Execute motion commands. Answer visual questions briefly using the current camera view while continuing the requested motion. A visual question is not a new motion command. Do not answer before the question is complete."


def live_audio_packet(input_features, feature_attention_mask, index):
    return dict(
        live_audio=True,
        first_window=index == 0,
        input_features=torch.as_tensor(input_features),
        feature_attention_mask=torch.as_tensor(feature_attention_mask),
        visual_features=None,
        camera_count=2,
        reply_label=0,
        answer_target="",
        available_seconds=0.6 + 0.4 * index,
    )
