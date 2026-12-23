"""VAD and fixed local ASR operate on emitted PCM, not generated text."""

from pathlib import Path
from math import gcd
import threading
import numpy as np
from ..io import sha256, digest

_PCM_PIPELINE_LOCK = threading.RLock()


def transcribe_pcm(pipe, audio, sample_rate, **kwargs):
    """Use predecoded PCM, bypassing Transformers' unused TorchCodec import.

    Transformers 4.57 probes this optional decoder even for NumPy input. It
    can be installed but unusable in an otherwise valid PCM-only environment.
    The availability override is scoped to this synchronous call and restored.
    No decoder, feature extraction, generation or timestamp option is changed.
    """
    from transformers.pipelines import automatic_speech_recognition as backend

    with _PCM_PIPELINE_LOCK:
        previous = backend.is_torchcodec_available
        backend.is_torchcodec_available = lambda: False
        try:
            return pipe(
                {"raw": np.asarray(audio, dtype=np.float32), "sampling_rate": sample_rate}, **kwargs
            )
        finally:
            backend.is_torchcodec_available = previous


def load_audio(path, sample_rate=16000):
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != sample_rate:
        g = gcd(int(sr), sample_rate)
        x = resample_poly(x, sample_rate // g, int(sr) // g)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite output audio")
    return x.astype(np.float32), sample_rate


def vad_intervals(audio, sr, *, aggressiveness=2, frame_ms=20, merge_gap_seconds=0.2):
    import webrtcvad

    if sr not in (8000, 16000, 32000, 48000) or frame_ms not in (10, 20, 30):
        raise ValueError("Unsupported WebRTC VAD geometry")
    detector = webrtcvad.Vad(aggressiveness)
    n = sr * frame_ms // 1000
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    frames = []
    for i in range(0, len(pcm), n):
        y = pcm[i : i + n]
        if len(y) < n:
            y = np.pad(y, (0, n - len(y)))
        frames.append(bool(detector.is_speech(y.tobytes(), sr)))
    spans = []
    start = None
    for i, active in enumerate(frames + [False]):
        if active and start is None:
            start = i * n / sr
        elif not active and start is not None:
            end = min(i * n / sr, len(audio) / sr)
            if spans and start - spans[-1][1] <= merge_gap_seconds:
                spans[-1][1] = end
            else:
                spans.append([start, end])
            start = None
    return spans


class WhisperASR:
    def __init__(self, path, device="cpu"):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        path = Path(path)
        if not path.is_dir():
            raise FileNotFoundError("Pinned ASR model not present")
        self.path = path
        dtype = torch.float32 if device == "cpu" else torch.float16
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            path, local_files_only=True, torch_dtype=dtype, attn_implementation="sdpa"
        ).to(device)
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            device=device,
            torch_dtype=dtype,
        )
        self.identity = {
            "path": str(path),
            "model_config_sha256": sha256(path / "config.json"),
            "backend": "transformers",
            "decode": "greedy",
            "timestamps": "word",
            "model_weights_sha256": sha256(path / "model.safetensors"),
            "generation_config_sha256": sha256(path / "generation_config.json"),
            "transformers_version": __import__("transformers").__version__,
        }

    def transcribe(self, audio, sr, language):
        out = transcribe_pcm(
            self.pipe,
            audio,
            sr,
            return_timestamps="word",
            generate_kwargs={
                "language": "chinese" if language == "zh" else "english",
                "task": "transcribe",
                "do_sample": False,
            },
        )
        return dict(text=out["text"], words=out.get("chunks", []), asr=self.identity)


def detect_utterance(
    path, language, asr, calibration, *, offset=0.0, utterance_id=None, intended_text=None
):
    if not calibration.get("frozen") or calibration.get("split") != "val":
        raise ValueError("Detectors must be calibrated on Val and frozen before Test")
    x, sr = load_audio(path)
    spans = vad_intervals(x, sr, **calibration["vad"])
    if not spans:
        return None
    transcription = asr.transcribe(x, sr, language) if asr is not None else None

    return dict(
        start=offset + spans[0][0],
        end=offset + spans[-1][1],
        audio_offset_seconds=offset,
        vad_spans=[[offset + a, offset + b] for a, b in spans],
        utterance_id=utterance_id,
        audio_path=str(path),
        audio_sha256=sha256(path),
        asr=transcription["text"] if transcription else None,
        asr_alignment=transcription,
        kind="unknown",
        intent_id=None,
        intended_text=intended_text,
    )


def calibrate_vad(delivery, output, *, samples=512, frame_ms=20):
    """Pre-Test technical calibration; automatic audio labels, not human intent GT.
    Select WebRTC aggressiveness by retained labelled speech fraction, with a
    silence false positive penalty. No Test recordings tune any threshold.
    """
    from ..io import write_json

    selected = []
    seen = set()
    for row, p in delivery.rows("val"):
        for event in row["duplex"]["inputs"]:
            receipt = event["audio"]
            path = delivery.asset(receipt["audio_path"])
            if path in seen or event["kind"] == "third_party":
                continue
            seen.add(path)
            selected.append((path, receipt))
            if len(selected) >= samples:
                break
        if len(selected) >= samples:
            break
    evaluations = []
    for level in (0, 1, 2, 3):
        retained = []
        start_errors = []
        silence_rates = []
        for path, receipt in selected:
            x, sr = load_audio(path)
            spans = vad_intervals(
                x, sr, aggressiveness=level, frame_ms=frame_ms, merge_gap_seconds=0.2
            )
            retained.append(bool(spans))
            if spans and receipt.get("speech_onset_seconds") is not None:
                start_errors.append(abs(spans[0][0] - float(receipt["speech_onset_seconds"])))
            silence = vad_intervals(
                np.zeros(sr, np.float32),
                sr,
                aggressiveness=level,
                frame_ms=frame_ms,
                merge_gap_seconds=0.2,
            )
            silence_rates.append(bool(silence))
        evaluations.append(
            dict(
                level=level,
                retained_fraction=float(np.mean(retained)),
                onset_mae=float(np.mean(start_errors)) if start_errors else None,
                silence_false_positive_fraction=float(np.mean(silence_rates)),
            )
        )
    best = sorted(
        evaluations,
        key=lambda x: (
            -x["retained_fraction"],
            x["onset_mae"] if x["onset_mae"] is not None else 1e9,
            x["silence_false_positive_fraction"],
            x["level"],
        ),
    )[0]
    result = dict(
        split="val",
        frozen=True,
        calibration_type="technical_VAD_only",
        human_behavior_calibrated=False,
        vad=dict(aggressiveness=best["level"], frame_ms=frame_ms, merge_gap_seconds=0.2),
        merge_gap_source="fixed_utterance_envelope; does_not_define_complete_stop",
        temporal_resolution_seconds=frame_ms / 1000,
        validation_assets=len(selected),
        trials=evaluations,
        asset_hashes=[sha256(p) for p, r in selected],
    )
    result["sha256"] = digest(result)
    write_json(output, result)
    return result
