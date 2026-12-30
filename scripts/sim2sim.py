import argparse
import json
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Run Movens-Live with closed-loop G1 tracking in MuJoCo."
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--backbone")
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--controller-root", required=True, type=Path)
    parser.add_argument(
        "--sim-python",
        type=Path,
        help="Simulator Python interpreter, defaults to <controller-root>/.venv_sim/bin/python",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/sim2sim"))
    parser.add_argument("--seed", type=int, default=260127)
    parser.add_argument("--no-speech", action="store_true")
    args = parser.parse_args()

    import numpy as np
    import torch

    from movens_live.runtime.media import VideoFrames, audio_packets, read_audio, write_speech
    from movens_live.runtime.policy import StreamingPolicy
    from movens_live.sim2sim.client import controller_paths, simulation

    root, simulator = controller_paths(args.controller_root, args.sim_python)
    if not torch.cuda.is_available():
        parser.error("Sim2Sim requires CUDA")
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    wave = read_audio(args.audio)
    policy = StreamingPolicy(
        args.checkpoint,
        initial_state=np.load(args.checkpoint / "initial_state.npy"),
        device="cuda:0",
        backbone=args.backbone,
        seed=args.seed,
        realtime=True,
        speech_output=None if args.no_speech else output / "utterances",
    )
    events, plans, sent = [], [], []
    video = None
    try:
        video = VideoFrames(args.video) if args.video else None
        with simulation(root, simulator, output, device) as sim:
            start = time.monotonic()
            for index, end, audio in audio_packets(wave):
                frames = video.packet(index) if video else None
                time.sleep(max(0, start + end - time.monotonic()))
                _, event = policy.step(audio, frames, seconds=end, observe=sim.observe)
                sent.append(sim.track(policy.planned_motion))
                plans.append(policy.planned_motion)
                events.append(event)
        answers = policy.finish()
    finally:
        if video is not None:
            video.close()
        if policy.voice is not None:
            policy.voice.close()

    np.savez_compressed(
        output / "windows.npz",
        feedback=sim.states,
        feedback_time=sim.timestamps,
        prediction=plans,
        sent_time=sent,
    )
    playback = write_speech(output, answers, sim.summary["frames"])
    report = {
        "fps": 50,
        "seed": args.seed,
        "simulation": sim.summary,
        "windows": events,
        "answers": answers,
        "playback": playback,
    }
    (output / "events.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"{len(events)} predictions, {len(sim.summary['received'])} packets received, "
        f"{sim.summary['frames']} simulated frames saved to {output}"
    )


if __name__ == "__main__":
    main()
