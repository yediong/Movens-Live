# Running Movens-Live

[Back to the README](../README.md) &emsp; [Prepared sessions](data.md)

<a id="sample"></a>

## Sample input

Extract the spoken instruction from the [welcome demo](https://movens-live.github.io/?task=turn-taking&clip=03#tasks) with FFmpeg. Run the inference command from the README in the same directory.

```bash
mkdir -p inputs
curl -fL https://movens-live.github.io/static/videos/tasks/turn-taking-03.mp4 -o inputs/welcome.mp4
ffmpeg -i inputs/welcome.mp4 -vn -ac 1 -ar 16000 input.wav
```

Use `--no-speech` to skip speech synthesis. For visual questions, use a camera recording synchronized with the audio.

## File formats

- `motion.npy` — 50 Hz, [29 joint angles](../movens_live/data/joints.py), root position (xyz) and orientation (wxyz). The first 0.6 s hold the initial pose.
- `speech.wav` — 24 kHz audio of the robot’s replies.
- `events.json` — Behavior decisions, reply triggers and playback times.

Each 0.4 s update uses 0.6 s of audio and optional 5 Hz video. The policy executes 20 frames and carries the remaining 10 into the next prediction. File replay uses the media clock.

<a id="scene"></a>

## G1 scene

```bash
git clone --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_mujoco.git assets/unitree_mujoco
git -C assets/unitree_mujoco sparse-checkout set unitree_robots/g1
git -C assets/unitree_mujoco checkout 1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d
```

On headless Linux, install EGL and OpenGL and run `export MUJOCO_GL=egl`. Omit `--audio` for silent playback. A physical robot needs a tracking controller.

<a id="export"></a>

## Export a checkpoint

Training starts from the backbone with a fresh optimizer. The reference run uses eight A800 80 GB GPUs. Set `RUN` to the directory containing `run_config.json` and `STEP` to a saved step. Choose a new output directory.

```bash
python scripts/export_checkpoint.py --run "$RUN" --checkpoint "$RUN/checkpoints/ckpt_$STEP" \
  --initial-state checkpoints/Movens-Live/initial_state.npy --output outputs/export
python scripts/check_release.py --checkpoint outputs/export
```

## Pinned model revisions

```bash
hf download Qwen/Qwen2.5-Omni-3B --revision f75b40e3da2003cdd6e1829b1f420ca70797c34e --local-dir checkpoints/Qwen2.5-Omni-3B
hf download Tinghong-Ye66/Movens-Live --revision f0369fce2c8d305f2a6672c7f79ff2df28e636b1 --local-dir checkpoints/Movens-Live
python scripts/check_release.py --checkpoint checkpoints/Movens-Live
```

## Environment checks

FlashAttention needs the CUDA toolkit and a C++ compiler. The GPU check runs a small attention operation. The test suite runs on CPU without model weights.

```bash
python scripts/check_release.py --gpu
python scripts/check_release.py --data data/prepared
python -m pip install -e '.[dev]'
python -m pytest -q
```

The tests cover a reduced motion branch, session packing, export, sampling and trajectory metrics. Reproducing the paper tables requires the original checkpoint, data and benchmark.
