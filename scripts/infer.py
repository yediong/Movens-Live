import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Run causal audio/video inference.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--video")
    parser.add_argument("--initial-state", required=True, help="Physical 36D pose in .npy format")
    parser.add_argument("--output", default="outputs/demo")
    parser.add_argument("--backbone")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=260127)
    parser.add_argument("--no-speech", action="store_true")
    args = parser.parse_args()
    import torch
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd
    from movens_live.runtime.policy import StreamingPolicy
    from movens_live.runtime.media import audio_packets, VideoFrames
    from movens_live.runtime.speech_worker import schedule_speech

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    wave, sr = sf.read(args.audio, dtype="float32", always_2d=True)
    if not len(wave) or not np.isfinite(wave).all():
        parser.error("Input audio must be nonempty and finite")
    wave = wave.mean(axis=1)
    divisor = gcd(sr, 16000)
    if sr != 16000:
        wave = resample_poly(wave, 16000 // divisor, sr // divisor).astype(np.float32)
    initial = np.load(args.initial_state)
    if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        parser.error("Inference requires CUDA. Run scripts/check_release.py --gpu.")
    policy = StreamingPolicy(
        args.checkpoint,
        initial_state=initial,
        device=args.device,
        backbone=args.backbone,
        seed=args.seed,
        speech_output=None if args.no_speech else output / "utterances",
    )
    video = None
    poses, events = [np.repeat(initial[None], 30, axis=0)], []
    try:
        video = VideoFrames(args.video) if args.video else None
        for index, end, audio in audio_packets(wave):
            motion, event = policy.step(audio, video.packet(index) if video else None, seconds=end)
            poses.append(motion)
            events.append(event)
        answers = policy.finish()
    finally:
        if video is not None:
            video.close()
        if policy.voice is not None:
            policy.voice.close()
    motion = np.concatenate(poses)
    np.save(output / "motion.npy", motion)
    segments = schedule_speech(answers)
    length = max(round(len(motion) / 50 * 24000), max((x["end"] for x in segments), default=0))
    playback = np.zeros(length, np.float32)
    for segment in segments:
        audio, sr = sf.read(output / "utterances" / segment["path"], dtype="float32")
        playback[segment["start"] : segment["end"]] = audio[
            segment["source_start"] : segment["source_end"]
        ]
    sf.write(output / "speech.wav", playback, 24000, subtype="FLOAT")
    (output / "events.json").write_text(
        json.dumps(
            {
                "fps": 50,
                "seed": args.seed,
                "timeline": "causal media replay; motion starts at 0.6 s; not a wall-clock latency benchmark",
                "windows": events,
                "answers": answers,
                "playback": segments,
            },
            indent=2,
        )
        + "\n"
    )
    print(output)


if __name__ == "__main__":
    main()
