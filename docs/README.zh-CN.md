<div align="center">

# <img src="assets/movens-live.svg" width="34" alt=""> Movens-Live

### 人形机器人全双工交互：语音与全身动作同步生成

<p>
  Tinghong&nbsp;Ye<sup>1,2,3,*</sup>,&ensp;Wendong&nbsp;Bu<sup>1,*</sup>,&ensp;Xinglei&nbsp;Pang<sup>1</sup>,&ensp;Zekai&nbsp;Li<sup>1</sup>,&ensp;Yujin&nbsp;Long<sup>1</sup>,&ensp;Zhiyuan&nbsp;Liu<sup>4</sup>,<br>
  Tao&nbsp;Ma<sup>5</sup>,&ensp;Juncheng&nbsp;Li<sup>1,✉︎</sup>,&ensp;Jun&nbsp;Xiao<sup>1</sup>,&ensp;Yueting&nbsp;Zhuang<sup>1</sup>,&ensp;Siliang&nbsp;Tang<sup>1</sup><br>
  <sub>* 共同第一作者&emsp;&emsp;✉︎ 通讯作者</sub>
</p>

<p>
  <a href="https://www.zju.edu.cn/english/" title="浙江大学"><picture><source media="(max-width: 650px)" srcset="assets/affiliations/zju-zh.svg" width="31%" height="90"><img src="assets/affiliations/zju-zh.svg" width="16%" height="90" alt="1 浙江大学"></picture></a>
  <a href="https://www.unitree.com/" title="宇树科技"><picture><source media="(max-width: 650px)" srcset="assets/affiliations/unitree-zh.svg" width="31%" height="90"><img src="assets/affiliations/unitree-zh.svg" width="16%" height="90" alt="2 宇树科技"></picture></a>
  <a href="https://www.antgroup.com/en" title="蚂蚁集团"><picture><source media="(max-width: 650px)" srcset="assets/affiliations/ant-zh.svg" width="31%" height="90"><img src="assets/affiliations/ant-zh.svg" width="16%" height="90" alt="3 蚂蚁集团"></picture></a>
  <a href="https://english.pku.edu.cn/" title="北京大学"><picture><source media="(max-width: 650px)" srcset="assets/affiliations/pku-zh.svg" width="31%" height="90"><img src="assets/affiliations/pku-zh.svg" width="16%" height="90" alt="4 北京大学"></picture></a>
  <a href="https://english.ucas.ac.cn/" title="中国科学院大学"><picture><source media="(max-width: 650px)" srcset="assets/affiliations/ucas-zh.svg" width="31%" height="90"><img src="assets/affiliations/ucas-zh.svg" width="16%" height="90" alt="5 中国科学院大学"></picture></a>
</p>

<p>
  <a href="https://movens-live.github.io/"><img src="assets/links/project-zh.svg" alt="项目主页"></a>
  <a href="https://movens-live.github.io/#video"><img src="assets/links/demo-zh.svg" alt="真机演示"></a>
  <a href="https://movens-live.github.io/#tasks"><img src="assets/links/tasks-zh.svg" alt="任务示例"></a>
  <a href="https://github.com/yediong/Movens-Live"><img src="assets/links/code-zh.svg" alt="GitHub 代码"></a>
  <a href="https://arxiv.org/abs/2612.33213"><img src="assets/links/paper-zh.svg" alt="arXiv 论文"></a>
  <a href="https://huggingface.co/Tinghong-Ye66/Movens-Live"><img src="assets/links/model-zh.svg" alt="模型权重"></a>
  <a href="https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex"><img src="assets/links/dataset-zh.svg" alt="数据集"></a>
  <a href="https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench"><img src="assets/links/benchmark-zh.svg" alt="评测基准"></a>
</p>

[English](../README.md) &nbsp;|&nbsp; **简体中文**

<p>
  <a href="https://arxiv.org/pdf/2612.33213#page=1"><img src="assets/overview.webp" width="900" alt="论文首图，展示交互场景、评测任务与动作时间线"></a>
</p>

</div>

**Movens-Live** 让宇树 G1 在说话和运动时继续听人说话。下面的演示中，G1 边后退边回答问题，听到新指令后改做另一个动作，听到一句“嗯，对”时则继续原来的动作。

<div align="center">
<table>
<tr>
  <td align="center" width="33%"><b>话轮交替</b></td>
  <td align="center" width="33%"><b>用户打断</b></td>
  <td align="center" width="33%"><b>听者反馈</b></td>
</tr>
<tr>
  <td align="center" width="33%"><a href="https://movens-live.github.io/static/videos/movens-live_demo.mp4#t=109.1,123.5"><img src="assets/turn-taking-zh.gif" width="100%" alt="用户问完后，机器人一边后退，一边回答“你手里拿着一台电脑。”"></a></td>
  <td align="center" width="33%"><a href="https://movens-live.github.io/?task=interruption&amp;clip=06#tasks"><img src="assets/interruption-zh.gif" width="100%" alt="机器人正在做削菜动作，听到新指令后改为向右跳"></a></td>
  <td align="center" width="33%"><a href="https://movens-live.github.io/?task=backchannel&amp;clip=04#tasks"><img src="assets/backchannel-zh.gif" width="100%" alt="听到简短的附和声，机器人继续完成举手动作"></a></td>
</tr>
<tr>
  <td align="center" width="33%"><b>句中停顿</b></td>
  <td align="center" width="33%"><b>犹豫与自我修正</b></td>
  <td align="center" width="33%"><b>第三方语音</b></td>
</tr>
<tr>
  <td align="center" width="33%"><a href="https://movens-live.github.io/?task=pause&amp;clip=07#tasks"><img src="assets/pause-zh.gif" width="100%" alt="等用户停顿后补完指令，机器人开始跳街舞"></a></td>
  <td align="center" width="33%"><a href="https://movens-live.github.io/?task=hesitation&amp;clip=03#tasks"><img src="assets/hesitation-zh.gif" width="100%" alt="用户改口后，机器人按照最后的要求摊手耸肩"></a></td>
  <td align="center" width="33%"><a href="https://movens-live.github.io/?task=third-party&amp;clip=04#tasks"><img src="assets/third-party-zh.gif" width="100%" alt="旁人正在交谈，机器人听从指令敬礼"></a></td>
</tr>
</table>
</div>

<p align="center"><sub>点击动图观看有声视频。</sub></p>

<a id="todo"></a>

## 开源进度

- [x] 推理权重
- [x] 训练脚本与离线推理
- [x] 本地验证与轨迹评测脚本
- [x] MuJoCo 闭环仿真（Sim2Sim）
- [x] Movens-Duplex 训练集与验证集标注
- [ ] Movens-Duplex Bench 评测数据与评分脚本（暂不公开）
- [ ] 宇树 G1 真机部署代码（Sim2Real）

## 目录

- [1. 安装](#1-安装)
- [2. 下载模型](#2-下载模型)
- [3. 离线推理](#3-离线推理)
- [4. 训练](#4-训练)
- [5. 评测](#5-评测)
- [6. 仿真部署](#6-仿真部署)
- [许可](#许可)
- [引用](#引用)

## 1. 安装

使用 Linux、Python 3.12 和 CUDA 12.6，显卡需为 NVIDIA Ampere 或更新架构。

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

## 2. 下载模型

```bash
hf download Qwen/Qwen2.5-Omni-3B --local-dir checkpoints/Qwen2.5-Omni-3B
hf download Tinghong-Ye66/Movens-Live --local-dir checkpoints/Movens-Live
```

公开的[推理权重](https://huggingface.co/Tinghong-Ye66/Movens-Live/blob/main/checkpoint.json)在论文实验后又经过 3,925 步动作微调。Movens-Live 加载器会直接读取保存的参数。

## 3. 离线推理

准备一段 `input.wav` 录音，或使用[示例音频](guide.zh-CN.md#sample)。如有同步视频，加上 `--video camera.mp4`。

```bash
python scripts/infer.py --checkpoint checkpoints/Movens-Live \
  --backbone checkpoints/Qwen2.5-Omni-3B \
  --initial-state checkpoints/Movens-Live/initial_state.npy \
  --audio input.wav --output outputs/demo
```

结果保存在 `outputs/demo/`，包括动作 `motion.npy`（50 Hz）、语音 `speech.wav`（24 kHz）和交互记录 `events.json`。

下载 [G1 场景](guide.zh-CN.md#scene)后，可将动作和语音渲染为视频。

```bash
python scripts/render.py --motion outputs/demo/motion.npy \
  --scene assets/unitree_mujoco/unitree_robots/g1/scene_29dof.xml \
  --audio outputs/demo/speech.wav --output outputs/demo.mp4
```

## 4. 训练

[Movens-Duplex](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex) 提供 258,045 条训练标注和 512 条验证标注。请先申请[原始动作与指令录音](https://huggingface.co/datasets/Tinghong-Ye22/hfd_data)的访问权限，再按[数据准备指南](data.zh-CN.md#训练张量)生成 `data/prepared`。

下方命令以单机八卡为例。论文实验使用的配置见[附录](https://arxiv.org/pdf/2612.33213#page=15)。

```bash
torchrun --standalone --nproc_per_node=8 scripts/train.py --config configs/train.json \
  --data data/prepared --backbone checkpoints/Qwen2.5-Omni-3B
```

[导出推理权重](guide.zh-CN.md#export)

## 5. 评测

[Movens-Duplex Bench](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench) 包含 1,024 段交互，覆盖六类任务。[查看评测样本](data.zh-CN.md#benchmark) 或阅读[预测格式与评分步骤](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench/blob/main/EVALUATION.md)。

计算基准分数时，先在评测输入上运行模型，再将预测结果交给评分脚本。

### 本地检查

`validation` 使用预处理好的会话计算验证损失。`trajectory` 计算轨迹误差，需另备逐帧对齐的参考动作 `reference.npy`。

```bash
python scripts/evaluate.py validation --checkpoint checkpoints/Movens-Live \
  --data data/prepared --backbone checkpoints/Qwen2.5-Omni-3B

python scripts/evaluate.py trajectory --prediction outputs/demo/motion.npy --reference reference.npy
```

## 6. 仿真部署

首次运行前请[配置控制器](guide.zh-CN.md#sim2sim)。[仿真脚本](../scripts/sim2sim.py)在 MuJoCo 中运行宇树 G1，将跟踪后的关节角和基座位姿反馈给模型，用于下一轮预测。

```bash
python scripts/sim2sim.py --checkpoint checkpoints/Movens-Live \
  --backbone checkpoints/Qwen2.5-Omni-3B \
  --controller-root assets/controller \
  --audio input.wav --output outputs/sim2sim
```

如有同步视频，加上 `--video camera.mp4`。运行结束后，可用 `outputs/sim2sim/motion.npy` [渲染仿真动作](guide.zh-CN.md#sim-render)。

## 许可

代码采用 [Apache 2.0](../LICENSE) 许可，第三方声明见 [NOTICE](../NOTICE)。模型权重适用[研究许可](https://huggingface.co/Tinghong-Ye66/Movens-Live/blob/main/LICENSE)。

## 引用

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
