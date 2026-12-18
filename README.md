<p align="center">
  <a href="https://movens-live.github.io/"><img src="docs/assets/movens-en.jpg" width="100%" alt="Movens-Live · Humanoid Full-Duplex Interaction with Concurrent Speech and Whole-Body Motion"></a>
</p>

<div align="center">

**[Project page](https://movens-live.github.io/)　·　[Paper](https://movens-live.github.io/static/movens-live.pdf)　·　[Model weights](https://huggingface.co/Tinghong-Ye66/Movens-Live)　·　[Demos](https://movens-live.github.io/#tasks)　·　[Citation](https://movens-live.github.io/#bibtex)**

English · [简体中文](README.zh-CN.md)

</div>

**Movens-Live** keeps listening while a humanoid moves and speaks. Ask a question mid-stride and the robot can answer while walking. Change the instruction and it can switch actions. A shared audio and video encoder feeds two branches that produce speech and whole-body motion at the same time.

<p align="center">
<a href="https://movens-live.github.io/?task=turn-taking&amp;clip=03#tasks"><img width="32%" src="docs/assets/turn-taking-03.jpg" alt="A welcoming gesture"></a>
<a href="https://movens-live.github.io/?task=interruption&amp;clip=06#tasks"><img width="32%" src="docs/assets/interruption-06.jpg" alt="Change the action"></a>
<a href="https://movens-live.github.io/?task=pause&amp;clip=07#tasks"><img width="32%" src="docs/assets/pause-07.jpg" alt="Wait through a pause"></a>
</p>

Select a recording to see when the person speaks and when the robot moves. From left to right, the robot waits for a complete request, switches from peeling vegetables to jumping right, then waits through a pause in a dance instruction.

## What you can run

| Task | Entry point | Requirements and scope |
|---|---|---|
| File inference | `infer.py` | CUDA, backbone and inference weights. The public export was updated after the paper experiments. |
| Training | `train.py` | Starts from the backbone and prepared sessions. The optimizer starts at step zero. |
| Evaluation | `evaluate.py` | Validation requires prepared sessions. Aligned trajectory metrics also run on CPU. |
| G1 playback | `render.py` | MuJoCo renders joint poses. Physical tracking and balance require a separate controller. |

The original training corpus, corpus preparation pipeline and full Movens-Duplex evaluation assets are not included. The public weights contain no optimizer state. Exact paper results cannot be reproduced from this release alone.

## Installation

For model runs use Linux x86-64, Python 3.10, CUDA 12.6 and an Ampere or newer NVIDIA GPU. Building FlashAttention requires a matching CUDA toolkit and a C++ compiler. The reference training setup uses eight A800 80 GB GPUs.

```bash
git clone https://github.com/yediong/Movens-Live.git
cd Movens-Live
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip 'setuptools>=77' wheel packaging ninja psutil
python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e '.[render,dev]'
MAX_JOBS=4 python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python scripts/check_release.py --gpu
```

## Run a recorded instruction

Download the backbone and the learned parameters separately. The check reads the weight file and verifies its SHA-256 against the release manifest.

```bash
hf download Qwen/Qwen2.5-Omni-3B --revision f75b40e3da2003cdd6e1829b1f420ca70797c34e --local-dir checkpoints/Qwen2.5-Omni-3B
hf download Tinghong-Ye66/Movens-Live --revision f0369fce2c8d305f2a6672c7f79ff2df28e636b1 --local-dir checkpoints/Movens-Live
python scripts/check_release.py --checkpoint checkpoints/Movens-Live
```

Use FFmpeg to extract the audio of the first example, or supply your own WAV file. For audiovisual input, add `--video camera.mp4` with the same time origin as the audio. Use the robot’s camera view for visual questions.

```bash
mkdir -p inputs
curl -fL https://movens-live.github.io/static/videos/tasks/turn-taking-03.mp4 -o inputs/welcome.mp4
ffmpeg -i inputs/welcome.mp4 -vn -ac 1 -ar 16000 inputs/welcome.wav
python infer.py --checkpoint checkpoints/Movens-Live \
  --backbone checkpoints/Qwen2.5-Omni-3B \
  --initial-state checkpoints/Movens-Live/initial_state.npy \
  --audio inputs/welcome.wav --output outputs/demo
```

The policy reads 0.6 seconds of audio every 0.4 seconds, with optional video at 5 Hz. Each update executes 20 of 30 predicted frames. The last 10 frames carry over to the next prediction. The file clock measures media time, not wall-clock latency.

- `motion.npy` — 50 Hz poses with [29 joints](movens_live/data/joints.py), root xyz and a wxyz quaternion. The initial pose fills the first 0.6 seconds.
- `speech.wav` — 24 kHz reply track. Use `--no-speech` to skip synthesis and write silence.
- `events.json` — Per-window behavior, reply triggers and playback timing.

## Render the motion

Use the official 29-DoF G1 scene. On headless Linux install EGL and OpenGL and set `MUJOCO_GL=egl`. For desktop playback use the default graphics backend.

```bash
git clone --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_mujoco.git assets/unitree_mujoco
git -C assets/unitree_mujoco sparse-checkout set unitree_robots/g1
git -C assets/unitree_mujoco checkout 1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d
python render.py --motion outputs/demo/motion.npy \
  --scene assets/unitree_mujoco/unitree_robots/g1/scene_29dof.xml \
  --audio outputs/demo/speech.wav --output outputs/demo.mp4
```

If the last reply continues past the motion, playback holds the last pose until the audio ends. Omit `--audio` for a silent video.

## Train and evaluate

Prepare **trusted** [training and validation sessions](docs/data.md). Check both manifests and a sample from each split before allocating GPUs. Use `--limit 0` to inspect every session.

```bash
python scripts/check_release.py --data data/prepared
torchrun --standalone --nproc_per_node=8 train.py --config configs/train.json \
  --data data/prepared --backbone checkpoints/Qwen2.5-Omni-3B
```

Checkpoints are written at completed session boundaries. To export a trained model, point `RUN` and `STEP` to an existing run and saved step. Use a new output directory.

```bash
python scripts/export_checkpoint.py --run "$RUN" --checkpoint "$RUN/checkpoints/ckpt_$STEP" \
  --initial-state checkpoints/Movens-Live/initial_state.npy --output outputs/export
python scripts/check_release.py --checkpoint outputs/export
```

Validation reports native losses and interaction decisions. Trajectory evaluation requires equal-length sequences with matching frame times and joint order. Both are diagnostics separate from the paper benchmark.

```bash
python evaluate.py validation --checkpoint checkpoints/Movens-Live \
  --data data/prepared --backbone checkpoints/Qwen2.5-Omni-3B
python evaluate.py trajectory --prediction outputs/demo/motion.npy --reference reference.npy
```

## Verification

Run `python -m pytest -q` without a GPU or downloaded weights after installing the development dependencies. The tests exercise a reduced motion branch, loss gradients, sampling, session packing, export, speech cancellation and trajectory metrics. Full CUDA training, speech generation and physical tracking require separate validation.

## Citation

```bibtex
@misc{ye2026movenslive,
  title  = {Movens-Live: Humanoid Full-Duplex Interaction with Concurrent Speech and Whole-Body Motion},
  author = {Ye, Tinghong and Bu, Wendong and Pang, Xinglei and Li, Zekai and Long, Yujin and Liu, Zhiyuan and Ma, Tao and Li, Juncheng and Xiao, Jun and Zhuang, Yueting and Tang, Siliang},
  year   = {2026},
  url    = {https://movens-live.github.io/}
}
```

## Licenses

The source code is distributed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attribution. The backbone and derived weights are governed by the [research license](https://huggingface.co/Tinghong-Ye66/Movens-Live/blob/main/LICENSE). Robot assets retain their upstream terms.
