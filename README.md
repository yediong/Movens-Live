<div align="center">

# Movens-Live

### Humanoid Full-Duplex Interaction with Concurrent Speech and Whole-Body Motion

<p>
  <a href="https://movens-live.github.io/"><img src="docs/assets/links/project.svg" alt="Project page"></a>
  <a href="https://movens-live.github.io/#video"><img src="docs/assets/links/demo.svg" alt="Video demo"></a>
  <a href="https://movens-live.github.io/#tasks"><img src="docs/assets/links/tasks.svg" alt="Task gallery"></a>
  <a href="https://github.com/yediong/Movens-Live"><img src="docs/assets/links/code.svg" alt="GitHub code"></a>
  <a href="https://movens-live.github.io/static/movens-live.pdf"><img src="docs/assets/links/paper.svg" alt="Paper (PDF)"></a>
  <a href="https://movens-live.github.io/#benchmark"><img src="docs/assets/links/benchmark.svg" alt="Movens-Duplex benchmark"></a>
  <a href="https://huggingface.co/Tinghong-Ye66/Movens-Live"><img src="docs/assets/links/model.svg" alt="Model checkpoints"></a>
</p>

English · [简体中文](README.zh-CN.md)

<p>
  <a href="https://movens-live.github.io/static/movens-live.pdf#page=1"><img src="docs/assets/overview.webp" width="900" alt="Figure 1. Movens-Live interaction, benchmark and timeline"></a>
</p>

</div>

**Movens-Live** lets a Unitree G1 listen, speak and move at the same time. It can answer a question mid-stride, switch actions when interrupted, or keep moving through a quick “mm-hmm.”

<div align="center">
<table>
<tr>
  <td align="center" width="33%"><b>Turn-taking</b></td>
  <td align="center" width="33%"><b>Interruption</b></td>
  <td align="center" width="33%"><b>Backchannel</b></td>
</tr>
<tr>
  <td align="center" width="33%"><a href="https://movens-live.github.io/static/videos/movens-live_demo.mp4#t=109.1,123.5"><img src="docs/assets/turn-taking.gif" width="100%" alt="The robot identifies a computer while walking backwards"></a></td>
  <td align="center" width="33%"><a href="https://movens-live.github.io/?task=interruption&amp;clip=06#tasks"><img src="docs/assets/interruption.gif" width="100%" alt="A request to jump interrupts a peeling gesture"></a></td>
  <td align="center" width="33%"><a href="https://movens-live.github.io/?task=backchannel&amp;clip=04#tasks"><img src="docs/assets/backchannel.gif" width="100%" alt="A brief acknowledgment leaves the arm gesture uninterrupted"></a></td>
</tr>
<tr>
  <td align="center" width="33%"><b>Pause</b></td>
  <td align="center" width="33%"><b>Hesitation</b></td>
  <td align="center" width="33%"><b>Third-party speech</b></td>
</tr>
<tr>
  <td align="center" width="33%"><a href="https://movens-live.github.io/?task=pause&amp;clip=07#tasks"><img src="docs/assets/pause.gif" width="100%" alt="The robot waits through a pause before starting a hip-hop routine"></a></td>
  <td align="center" width="33%"><a href="https://movens-live.github.io/?task=hesitation&amp;clip=03#tasks"><img src="docs/assets/hesitation.gif" width="100%" alt="The speaker changes their mind and the robot shrugs"></a></td>
  <td align="center" width="33%"><a href="https://movens-live.github.io/?task=third-party&amp;clip=04#tasks"><img src="docs/assets/third-party.gif" width="100%" alt="The robot salutes despite conversation in the background"></a></td>
</tr>
</table>
</div>

<p align="center"><sub>Click a clip for sound · <a href="https://movens-live.github.io/#tasks">All 24 recordings</a> · <a href="https://movens-live.github.io/#video">Full demo (6:58)</a></sub></p>

## TODO

**Movens-Live** · Released

- [x] Pretrained model weights · [Hugging Face](https://huggingface.co/Tinghong-Ye66/Movens-Live)
- [x] Streaming speech and motion generation · [StreamingPolicy](movens_live/runtime/policy.py)
- [x] Offline inference from audio and optional video · [infer.py](infer.py)
- [x] Training code and configuration · [train.py](train.py) · [train.json](configs/train.json)
- [x] Joint and root trajectory metrics · [evaluate.py](evaluate.py)
- [x] Unitree G1 motion playback in MuJoCo · [render.py](render.py)

**Movens-Live** · Pending release

- [ ] Closed-loop simulation deployment (Sim2Sim)
- [ ] Real-world deployment on Unitree G1 (Sim2Real)

**Movens-Duplex** · Pending release

- [ ] Training and validation sets
- [ ] Data preprocessing scripts
- [ ] Test set for all six interaction tasks (1,024 human-verified sessions)
- [ ] Official benchmark evaluation scripts

## Table of contents

[Install](#1-install) · [Download models](#2-download-models) · [Offline inference](#3-offline-inference) · [Training](#4-training) · [Evaluation](#5-evaluation) · [MuJoCo playback](#6-mujoco-playback)

## 1. Install

Linux · Python 3.10 · CUDA 12.6 · NVIDIA Ampere or newer

```bash
git clone https://github.com/yediong/Movens-Live.git
cd Movens-Live
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip 'setuptools>=77' wheel packaging ninja psutil
python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e '.[render]'
MAX_JOBS=4 python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
```

## 2. Download models

```bash
hf download Qwen/Qwen2.5-Omni-3B --local-dir checkpoints/Qwen2.5-Omni-3B
hf download Tinghong-Ye66/Movens-Live --local-dir checkpoints/Movens-Live
```

The public weights were updated after the paper experiments and are for inference only.

## 3. Offline inference

Use your own `input.wav` or [try a sample](docs/guide.md#sample). Add `--video camera.mp4` for synchronized video.

```bash
python infer.py --checkpoint checkpoints/Movens-Live \
  --backbone checkpoints/Qwen2.5-Omni-3B \
  --initial-state checkpoints/Movens-Live/initial_state.npy \
  --audio input.wav --output outputs/demo
```

Outputs in `outputs/demo/` include `motion.npy` (50 Hz), `speech.wav` (24 kHz) and `events.json`.

## 4. Training

Prepare [training and validation sessions](docs/data.md) before launching the eight-GPU run.

```bash
torchrun --standalone --nproc_per_node=8 train.py --config configs/train.json \
  --data data/prepared --backbone checkpoints/Qwen2.5-Omni-3B
```

[Export a checkpoint](docs/guide.md#export)

## 5. Evaluation

Validate on prepared sessions or compare two time-aligned trajectories.

```bash
python evaluate.py validation --checkpoint checkpoints/Movens-Live \
  --data data/prepared --backbone checkpoints/Qwen2.5-Omni-3B

python evaluate.py trajectory --prediction outputs/demo/motion.npy --reference reference.npy
```

## 6. MuJoCo playback

Download the [29-DoF G1 scene](docs/guide.md#scene) for kinematic playback.

```bash
python render.py --motion outputs/demo/motion.npy \
  --scene assets/unitree_mujoco/unitree_robots/g1/scene_29dof.xml \
  --audio outputs/demo/speech.wav --output outputs/demo.mp4
```

## License

Code · [Apache 2.0](LICENSE) · [NOTICE](NOTICE)　|　Weights · [Research license](https://huggingface.co/Tinghong-Ye66/Movens-Live/blob/main/LICENSE)

## Citation

```bibtex
@misc{ye2026movenslive,
  title  = {Movens-Live: Humanoid Full-Duplex Interaction with Concurrent Speech and Whole-Body Motion},
  author = {Ye, Tinghong and Bu, Wendong and Pang, Xinglei and Li, Zekai and Long, Yujin and Liu, Zhiyuan and Ma, Tao and Li, Juncheng and Xiao, Jun and Zhuang, Yueting and Tang, Siliang},
  year   = {2026},
  url    = {https://movens-live.github.io/}
}
```
