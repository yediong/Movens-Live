<div align="center">

# Movens-Live

### 人形机器人全双工交互：语音与全身动作同步生成

<p>
  <a href="https://movens-live.github.io/"><img src="docs/assets/links/project-zh.svg" alt="项目主页"></a>
  <a href="https://movens-live.github.io/#video"><img src="docs/assets/links/demo-zh.svg" alt="真机演示"></a>
  <a href="https://movens-live.github.io/#tasks"><img src="docs/assets/links/tasks-zh.svg" alt="任务示例"></a>
  <a href="https://github.com/yediong/Movens-Live"><img src="docs/assets/links/code-zh.svg" alt="GitHub 代码"></a>
  <a href="https://movens-live.github.io/static/movens-live.pdf"><img src="docs/assets/links/paper-zh.svg" alt="论文"></a>
  <a href="https://movens-live.github.io/#benchmark"><img src="docs/assets/links/benchmark-zh.svg" alt="Movens-Duplex 评测"></a>
  <a href="https://huggingface.co/Tinghong-Ye66/Movens-Live"><img src="docs/assets/links/model-zh.svg" alt="模型权重"></a>
</p>

[English](README.md) · 简体中文

<p>
  <a href="https://movens-live.github.io/static/movens-live.pdf#page=1"><img src="docs/assets/overview.webp" width="900" alt="论文首图，展示交互场景、评测任务与动作时间线"></a>
</p>

</div>

**Movens-Live** 让宇树 G1 在说话和运动时持续听取新指令。它可以边走边回答问题，被打断时切换动作，听到一声“嗯”则继续原来的动作。

<div align="center">
<table>
<tr>
  <td align="center" width="33%"><b>边走边答</b></td>
  <td align="center" width="33%"><b>中途打断</b></td>
  <td align="center" width="33%"><b>简短附和</b></td>
</tr>
<tr>
  <td align="center" width="33%"><a href="https://movens-live.github.io/static/videos/movens-live_demo.mp4#t=109.1,123.5"><img src="docs/assets/turn-taking-zh.gif" width="100%" alt="机器人一边后退，一边回答对方手里拿着什么"></a></td>
  <td align="center" width="33%"><a href="https://movens-live.github.io/?task=interruption&amp;clip=06#tasks"><img src="docs/assets/interruption-zh.gif" width="100%" alt="机器人正在做削菜动作，听到新指令后改为向右跳"></a></td>
  <td align="center" width="33%"><a href="https://movens-live.github.io/?task=backchannel&amp;clip=04#tasks"><img src="docs/assets/backchannel-zh.gif" width="100%" alt="听到简短的附和声，机器人继续完成举手动作"></a></td>
</tr>
<tr>
  <td align="center" width="33%"><b>句中停顿</b></td>
  <td align="center" width="33%"><b>临时改口</b></td>
  <td align="center" width="33%"><b>旁人说话</b></td>
</tr>
<tr>
  <td align="center" width="33%"><a href="https://movens-live.github.io/?task=pause&amp;clip=07#tasks"><img src="docs/assets/pause-zh.gif" width="100%" alt="等用户停顿后补完指令，机器人开始跳街舞"></a></td>
  <td align="center" width="33%"><a href="https://movens-live.github.io/?task=hesitation&amp;clip=03#tasks"><img src="docs/assets/hesitation-zh.gif" width="100%" alt="用户改口后，机器人按照最后的要求摊手耸肩"></a></td>
  <td align="center" width="33%"><a href="https://movens-live.github.io/?task=third-party&amp;clip=04#tasks"><img src="docs/assets/third-party-zh.gif" width="100%" alt="旁人正在交谈，机器人听从指令敬礼"></a></td>
</tr>
</table>
</div>

<p align="center"><sub>点击动图听原声 · <a href="https://movens-live.github.io/#tasks">全部 24 段演示</a> · <a href="https://movens-live.github.io/#video">完整演示（6 分 58 秒）</a></sub></p>

## TODO

**Movens-Live** · 已发布

- [x] 预训练模型权重 · [Hugging Face](https://huggingface.co/Tinghong-Ye66/Movens-Live)
- [x] 语音与全身动作的流式生成 · [StreamingPolicy](movens_live/runtime/policy.py)
- [x] 纯音频及音视频离线推理 · [infer.py](infer.py)
- [x] 训练代码与配置 · [train.py](train.py) · [train.json](configs/train.json)
- [x] 关节与根节点轨迹误差评测 · [evaluate.py](evaluate.py)
- [x] 宇树 G1 动作回放（MuJoCo） · [render.py](render.py)

**Movens-Live** · 待发布

- [ ] 闭环仿真部署（Sim2Sim）
- [ ] 宇树 G1 真机部署（Sim2Real）

**Movens-Duplex** · 待发布

- [ ] 训练集与验证集
- [ ] 数据预处理脚本
- [ ] 覆盖六类交互任务的测试集（1,024 段人工核验的会话）
- [ ] 官方基准评测脚本

## 目录

[安装](#1-安装) · [下载模型](#2-下载模型) · [离线推理](#3-离线推理) · [训练](#4-训练) · [评测](#5-评测) · [MuJoCo 回放](#6-mujoco-回放)

## 1. 安装

Linux · Python 3.10 · CUDA 12.6 · 英伟达安培架构或更新的显卡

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

## 2. 下载模型

```bash
hf download Qwen/Qwen2.5-Omni-3B --local-dir checkpoints/Qwen2.5-Omni-3B
hf download Tinghong-Ye66/Movens-Live --local-dir checkpoints/Movens-Live
```

公开权重在论文实验后更新，仅供推理使用。

## 3. 离线推理

准备一段 `input.wav` 录音，或使用[示例音频](docs/guide.zh-CN.md#sample)。如有同步视频，加上 `--video camera.mp4`。

```bash
python infer.py --checkpoint checkpoints/Movens-Live \
  --backbone checkpoints/Qwen2.5-Omni-3B \
  --initial-state checkpoints/Movens-Live/initial_state.npy \
  --audio input.wav --output outputs/demo
```

结果保存在 `outputs/demo/`，包括动作 `motion.npy`（50 Hz）、语音 `speech.wav`（24 kHz）和交互记录 `events.json`。

## 4. 训练

按[数据格式](docs/data.zh-CN.md)准备训练与验证会话。以下示例使用八张显卡。

```bash
torchrun --standalone --nproc_per_node=8 train.py --config configs/train.json \
  --data data/prepared --backbone checkpoints/Qwen2.5-Omni-3B
```

[导出推理权重](docs/guide.zh-CN.md#export)

## 5. 评测

在验证集上计算损失，或比较两条时间对齐的轨迹。

```bash
python evaluate.py validation --checkpoint checkpoints/Movens-Live \
  --data data/prepared --backbone checkpoints/Qwen2.5-Omni-3B

python evaluate.py trajectory --prediction outputs/demo/motion.npy --reference reference.npy
```

## 6. MuJoCo 回放

下载 [G1 的 29 自由度场景](docs/guide.zh-CN.md#scene)后逐帧回放动作。

```bash
python render.py --motion outputs/demo/motion.npy \
  --scene assets/unitree_mujoco/unitree_robots/g1/scene_29dof.xml \
  --audio outputs/demo/speech.wav --output outputs/demo.mp4
```

## 许可

代码 · [Apache 2.0](LICENSE) · [NOTICE](NOTICE)　|　权重 · [研究许可](https://huggingface.co/Tinghong-Ye66/Movens-Live/blob/main/LICENSE)

## 引用

```bibtex
@misc{ye2026movenslive,
  title  = {Movens-Live: Humanoid Full-Duplex Interaction with Concurrent Speech and Whole-Body Motion},
  author = {Ye, Tinghong and Bu, Wendong and Pang, Xinglei and Li, Zekai and Long, Yujin and Liu, Zhiyuan and Ma, Tao and Li, Juncheng and Xiao, Jun and Zhuang, Yueting and Tang, Siliang},
  year   = {2026},
  url    = {https://movens-live.github.io/}
}
```
