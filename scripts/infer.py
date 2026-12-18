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
    import numpy as np
    import torch

    from movens_live.runtime.media import VideoFrames, audio_packets, read_audio, write_speech
    from movens_live.runtime.policy import StreamingPolicy

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    wave = read_audio(args.audio)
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
    segments = write_speech(output, answers, len(motion))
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
