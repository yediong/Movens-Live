from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from movens_live.checkpoint import load_model
from movens_live.config.io import load_config
from movens_live.data.qwen_streaming_audio import prepare_qwen_streaming_audio_window
from movens_live.data.live_multimodal_overlay import live_audio_packet
from .motion_rollout import (
    _flow_action,
    _stationary_future_progress,
    build_model_states_from_abs,
    clamp_generated_actions,
    decode_action_chunk,
    next_rtc_prefix,
)
from .rollout import ReplyDebounce, inplace_future_progress
from .vision import PairEncoder, pixels_batch


class StreamingPolicy:
    """One causal session. Each packet yields 20 poses at 50 Hz."""

    def __init__(
        self,
        checkpoint,
        *,
        initial_state,
        device="cuda:0",
        backbone=None,
        seed=260127,
        speech_output=None,
    ):
        self.config = load_config(Path(checkpoint) / "config.json")
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.model = load_model(checkpoint, device=device, config=self.config, backbone=backbone)
        self.field = self.config.data.transform.field
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.current = np.asarray(initial_state, dtype=np.float32).copy()
        if self.current.shape != (36,):
            raise ValueError("Initial state must contain 29 joints, xyz and quaternion wxyz")
        self.cache = self.model.begin_source(["session"])
        self.index, self.progress, self.duration = 0, 0, 1000
        self.known, self.old_control, self.vision = None, None, None
        self.debounce = ReplyDebounce()
        self.voice = None
        if speech_output is not None:
            from .speech_worker import SpeechWorker

            self.voice = SpeechWorker(
                self.model, self.config.model.model_name_or_path, speech_output
            )

    @torch.inference_mode()
    def step(self, audio, frames=None, *, seconds):
        features = prepare_qwen_streaming_audio_window(
            self.model.vlm_processor, audio, first_window=self.index == 0
        )
        packet = live_audio_packet(
            features["stream_input_features"], features["stream_feature_attention_mask"], self.index
        )
        packet.pop("reply_label", None)
        packet.pop("answer_target", None)
        if frames is not None:
            if self.vision is None:
                self.vision = PairEncoder(
                    SimpleNamespace(visual=self.model.vlm_model.visual),
                    self.model.vlm_processor.video_processor,
                    2,
                    [np.zeros((2, 224, 224, 3), np.uint8)],
                )
            pairs = [frames[i : i + 2] for i in range(0, len(frames), 2)]
            pixels = pixels_batch(self.model.vlm_processor.video_processor, pairs, 2)
            vision = self.vision.encode(pixels, len(pairs)).reshape(-1, 2048)
            packet.update(
                camera_count=len(frames),
                video_second_per_grid=0.4,
                visual_bf16_bits=vision.view(torch.uint16).numpy(),
            )
        self.model.speech_packets = [packet]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            condition = self.model._encode_qwen_stream_input(
                source_ids=["session"], cache=self.cache, update_semantic_cache=True
            )
        self.cache = condition.kv_cache
        control = int(condition.control_logits.argmax(-1).item())
        reply = float(self.model.reply_logits.softmax(-1)[0, 1])
        trigger = self.debounce.update(reply)
        if trigger and self.voice is not None:
            self.voice.submit(self.cache, window=self.index, seconds=seconds)
        if control == 1 and self.old_control != 1:
            self.progress = 0
            self.duration = max(
                1, round(float(torch.expm1(condition.motion_duration_log1p_seconds[0])) * 50)
            )
        future = (
            inplace_future_progress(self.progress, self.duration)
            if control == 1
            else _stationary_future_progress(1000)
        )
        state = build_model_states_from_abs([self.current], textop_actions=True, odim=40)
        if self.field.normalize_state:
            state = self.field.normalize_state_func(state)
        prediction = _flow_action(
            self.model,
            condition,
            known_prefix=self.known,
            states=torch.as_tensor(state[None], device=self.device),
            future_progress=torch.as_tensor(future[None], device=self.device),
            num_inference_steps=10,
            generator=self.generator,
        )
        prediction = clamp_generated_actions(prediction, self.known)
        normalized = prediction[0].float().cpu().numpy()
        absolute = decode_action_chunk(normalized, self.current, self.field)
        self.known = torch.as_tensor(
            next_rtc_prefix(normalized, self.current, absolute[19], self.field)[None],
            device=self.device,
        )
        self.current = absolute[19].copy()
        if control == 1:
            self.progress += 20
        self.old_control = control
        self.cache.detach()
        self.index += 1
        return absolute[:20], {
            "window": self.index - 1,
            "input_end": seconds,
            "behavior": ("listen", "motion", "idle")[control],
            "reply_probability": reply,
            "reply_trigger": trigger,
        }

    def finish(self):
        return self.voice.finish() if self.voice is not None else []
