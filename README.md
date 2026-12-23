<div align="center">

# <img src="docs/assets/movens-live.svg" width="34" alt=""> Movens-Live

### Humanoid Full-Duplex Interaction with Concurrent Speech and Whole-Body Motion

<p>
  Tinghong&nbsp;Ye<sup>1,2,3,*</sup>,&ensp;Wendong&nbsp;Bu<sup>1,*</sup>,&ensp;Xinglei&nbsp;Pang<sup>1</sup>,&ensp;Zekai&nbsp;Li<sup>1</sup>,&ensp;Yujin&nbsp;Long<sup>1</sup>,&ensp;Zhiyuan&nbsp;Liu<sup>4</sup>,<br>
  Tao&nbsp;Ma<sup>5</sup>,&ensp;Juncheng&nbsp;Li<sup>1,✉︎</sup>,&ensp;Jun&nbsp;Xiao<sup>1</sup>,&ensp;Yueting&nbsp;Zhuang<sup>1</sup>,&ensp;Siliang&nbsp;Tang<sup>1</sup><br>
  <sub>* Equal contribution&emsp;&emsp;✉︎ Corresponding author</sub>
</p>

<p>
  <a href="https://www.zju.edu.cn/english/" title="Zhejiang University"><picture><source media="(max-width: 585px), (min-width: 768px) and (max-width: 899px)" srcset="docs/assets/affiliations/zju.svg" width="31%" height="111"><img src="docs/assets/affiliations/zju.svg" width="19%" height="111" alt="1 Zhejiang University"></picture></a>
  <a href="https://www.unitree.com/" title="Unitree Robotics"><picture><source media="(max-width: 585px), (min-width: 768px) and (max-width: 899px)" srcset="docs/assets/affiliations/unitree.svg" width="31%" height="111"><img src="docs/assets/affiliations/unitree.svg" width="19%" height="111" alt="2 Unitree Robotics"></picture></a>
  <a href="https://www.antgroup.com/en" title="Ant Group"><picture><source media="(max-width: 585px), (min-width: 768px) and (max-width: 899px)" srcset="docs/assets/affiliations/ant.svg" width="31%" height="111"><img src="docs/assets/affiliations/ant.svg" width="19%" height="111" alt="3 Ant Group"></picture></a>
  <a href="https://english.pku.edu.cn/" title="Peking University"><picture><source media="(max-width: 585px), (min-width: 768px) and (max-width: 899px)" srcset="docs/assets/affiliations/pku.svg" width="31%" height="111"><img src="docs/assets/affiliations/pku.svg" width="19%" height="111" alt="4 Peking University"></picture></a>
  <a href="https://english.ucas.ac.cn/" title="University of Chinese Academy of Sciences"><picture><source media="(max-width: 585px), (min-width: 768px) and (max-width: 899px)" srcset="docs/assets/affiliations/ucas.svg" width="31%" height="111"><img src="docs/assets/affiliations/ucas.svg" width="19%" height="111" alt="5 University of Chinese Academy of Sciences"></picture></a>
</p>

<p>
  <a href="https://movens-live.github.io/"><img src="docs/assets/links/project.svg" alt="Project page"></a>
  <a href="https://movens-live.github.io/#video"><img src="docs/assets/links/demo.svg" alt="Video demo"></a>
  <a href="https://movens-live.github.io/#tasks"><img src="docs/assets/links/tasks.svg" alt="Task gallery"></a>
  <a href="https://github.com/yediong/Movens-Live"><img src="docs/assets/links/code.svg" alt="GitHub code"></a>
  <a href="https://arxiv.org/abs/2612.33213"><img src="docs/assets/links/paper.svg" alt="arXiv paper"></a>
  <a href="https://huggingface.co/Tinghong-Ye66/Movens-Live"><img src="docs/assets/links/model.svg" alt="Model weights"></a>
  <a href="https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex"><img src="docs/assets/links/dataset.svg" alt="Dataset"></a>
  <a href="https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench"><img src="docs/assets/links/benchmark.svg" alt="Benchmark"></a>
</p>

**English** &nbsp;|&nbsp; [简体中文](docs/README.zh-CN.md)

<p>
  <a href="https://arxiv.org/pdf/2612.33213#page=1"><img src="docs/assets/overview.webp" width="900" alt="Figure 1. Movens-Live interaction, benchmark and timeline"></a>
</p>

</div>

**Movens-Live** lets a Unitree G1 listen, speak and move at the same time. In the clips below, G1 answers a question while walking backwards, switches actions when interrupted and keeps moving through a brief “mm-hmm.”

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

<p align="center"><sub>Click a GIF to watch with sound.</sub></p>

<a id="todo"></a>

## Release checklist

- [x] Inference weights
- [x] Training scripts and offline inference
- [x] Local validation and trajectory evaluation scripts
- [x] Closed-loop simulation in MuJoCo (Sim2Sim)
- [x] Movens-Duplex training and validation annotations
- [ ] Movens-Duplex Bench data and scoring scripts (currently private)
- [ ] Unitree G1 deployment code (Sim2Real)

## Table of Contents

- [1. Install](#1-install)
- [2. Download Models](#2-download-models)
- [3. Offline Inference](#3-offline-inference)
- [4. Training](#4-training)
- [5. Evaluation](#5-evaluation)
- [6. Sim2Sim](#6-sim2sim)
- [License](#license)
- [Citation](#citation)

## 1. Install

Use Linux with Python 3.12, CUDA 12.6 and an NVIDIA Ampere or newer GPU.

```bash
git clone https://github.com/yediong/Movens-Live.git
cd Movens-Live
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip 'setuptools>=77' wheel packaging ninja psutil
python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e '.[render]'
MAX_JOBS=4 python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
```

## 2. Download Models

```bash
hf download Qwen/Qwen2.5-Omni-3B --local-dir checkpoints/Qwen2.5-Omni-3B
hf download Tinghong-Ye66/Movens-Live --local-dir checkpoints/Movens-Live
```

The public [inference weights](https://huggingface.co/Tinghong-Ye66/Movens-Live/blob/main/checkpoint.json) include 3,925 steps of motion fine-tuning after the paper experiments. The Movens-Live loader reads the saved parameters directly.

## 3. Offline Inference

Use your own `input.wav` or [try a sample](docs/guide.md#sample). Add `--video camera.mp4` for synchronized video.

```bash
python scripts/infer.py --checkpoint checkpoints/Movens-Live \
  --backbone checkpoints/Qwen2.5-Omni-3B \
  --initial-state checkpoints/Movens-Live/initial_state.npy \
  --audio input.wav --output outputs/demo
```

Outputs in `outputs/demo/` include `motion.npy` (50 Hz), `speech.wav` (24 kHz) and `events.json`.

Download the [G1 scene](docs/guide.md#scene) to render the motion and speech as an MP4.

```bash
python scripts/render.py --motion outputs/demo/motion.npy \
  --scene assets/unitree_mujoco/unitree_robots/g1/scene_29dof.xml \
  --audio outputs/demo/speech.wav --output outputs/demo.mp4
```

## 4. Training

[Movens-Duplex](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex) provides annotations for 258,045 training and 512 validation sessions. Request access to the [source motions and instruction recordings](https://huggingface.co/datasets/Tinghong-Ye22/hfd_data), then [prepare the training data](docs/data.md#training-tensors) in `data/prepared`.

This example uses eight GPUs on one machine. See the [appendix](https://arxiv.org/pdf/2612.33213#page=15) for the training setup used in the paper.

```bash
torchrun --standalone --nproc_per_node=8 scripts/train.py --config configs/train.json \
  --data data/prepared --backbone checkpoints/Qwen2.5-Omni-3B
```

[Export a checkpoint](docs/guide.md#export)

## 5. Evaluation

[Movens-Duplex Bench](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench) covers six interaction tasks across 1,024 sessions. [Preview a session](docs/data.md#benchmark) or see [prediction formats and scoring instructions](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench/blob/main/EVALUATION.md).

To obtain benchmark scores, run your model on the benchmark inputs and pass its predictions to the scorers.

### Local checks

`validation` measures loss on prepared sessions. `trajectory` measures pose errors against a frame-aligned reference motion you supply as `reference.npy`.

```bash
python scripts/evaluate.py validation --checkpoint checkpoints/Movens-Live \
  --data data/prepared --backbone checkpoints/Qwen2.5-Omni-3B

python scripts/evaluate.py trajectory --prediction outputs/demo/motion.npy --reference reference.npy
```

## 6. Sim2Sim

[Set up the controller](docs/guide.md#sim2sim) once. The [Sim2Sim script](scripts/sim2sim.py) runs a Unitree G1 in MuJoCo and feeds its measured joint angles and base pose back into each prediction.

```bash
python scripts/sim2sim.py --checkpoint checkpoints/Movens-Live \
  --backbone checkpoints/Qwen2.5-Omni-3B \
  --controller-root assets/controller \
  --audio input.wav --output outputs/sim2sim
```

Add `--video camera.mp4` for synchronized video. [Render the simulated motion](docs/guide.md#sim-render) from `outputs/sim2sim/motion.npy`.

## License

The code uses [Apache 2.0](LICENSE) (see [NOTICE](NOTICE)). Model weights use a separate [research license](https://huggingface.co/Tinghong-Ye66/Movens-Live/blob/main/LICENSE).

## Citation

```bibtex
@misc{ye2026movenslive,
  title         = {Movens-Live: Humanoid Full-Duplex Interaction with Concurrent Speech and Whole-Body Motion},
  author        = {Ye, Tinghong and Bu, Wendong and Pang, Xinglei and Li, Zekai and Long, Yujin and Liu, Zhiyuan and Ma, Tao and Li, Juncheng and Xiao, Jun and Zhuang, Yueting and Tang, Siliang},
  year          = {2026},
  eprint        = {2612.33213},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.33213}
}
```
