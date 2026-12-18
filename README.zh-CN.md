<p align="center">
  <a href="https://movens-live.github.io/"><img src="docs/assets/movens-zh.jpg" width="100%" alt="Movens-Live · 语音与全身动作同步生成的人形机器人全双工交互"></a>
</p>

<div align="center">

**[项目主页](https://movens-live.github.io/)　·　[论文](https://movens-live.github.io/static/movens-live.pdf)　·　[模型权重](https://huggingface.co/Tinghong-Ye66/Movens-Live)　·　[真机演示](https://movens-live.github.io/#tasks)　·　[引用](https://movens-live.github.io/#bibtex)**

[English](README.md) · 简体中文

</div>

**Movens-Live** 让人形机器人在说话和做动作时持续听取新指令。行走时被提问，它可以边走边回答。听到新的动作要求，它也能中途切换。语音与动作分支共享音视频输入，分别生成语音和全身动作。

<p align="center">
<a href="https://movens-live.github.io/?task=turn-taking&amp;clip=03#tasks"><img width="32%" src="docs/assets/turn-taking-03.jpg" alt="张开双臂欢迎来客"></a>
<a href="https://movens-live.github.io/?task=interruption&amp;clip=06#tasks"><img width="32%" src="docs/assets/interruption-06.jpg" alt="中途切换动作"></a>
<a href="https://movens-live.github.io/?task=pause&amp;clip=07#tasks"><img width="32%" src="docs/assets/pause-07.jpg" alt="等人说完再跳舞"></a>
</p>

点击上方任一画面，查看人声与动作的时间线。从左到右分别是听完指令后张开双臂、削菜时改为向右跳，以及等用户停顿后补完指令再跳舞。

## 可运行的内容

| 任务 | 入口 | 条件与范围 |
|---|---|---|
| 文件推理 | `infer.py` | 需要 CUDA、基础模型和推理权重。公开权重在论文实验后更新过。 |
| 训练 | `train.py` | 从基础模型和预处理会话开始，优化器从第零步初始化。 |
| 评测 | `evaluate.py` | 验证集评测需要预处理会话。对齐轨迹指标可在 CPU 上计算。 |
| G1 回放 | `render.py` | MuJoCo 按姿态逐帧渲染。物理跟踪和平衡控制需要另配控制器。 |

当前未提供原始语料、完整的数据预处理流程和 Movens-Duplex 评测资源。公开推理权重不含优化器状态。仅凭本次发布的材料无法完整复现论文数值。

## 安装

模型运行环境为 Linux x86-64、Python 3.10、CUDA 12.6 和安培架构或更新的英伟达显卡。编译 FlashAttention 需要配套的 CUDA 工具包及 C++ 编译器。参考训练配置使用八张 80 GB 的 A800。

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

## 用一条录音推理

分别下载基础模型和训练得到的增量参数。检查脚本会读取权重文件，按发布清单核验 SHA-256。

```bash
hf download Qwen/Qwen2.5-Omni-3B --revision f75b40e3da2003cdd6e1829b1f420ca70797c34e --local-dir checkpoints/Qwen2.5-Omni-3B
hf download Tinghong-Ye66/Movens-Live --revision f0369fce2c8d305f2a6672c7f79ff2df28e636b1 --local-dir checkpoints/Movens-Live
python scripts/check_release.py --checkpoint checkpoints/Movens-Live
```

用 FFmpeg 提取第一个演示中的声音，或换成自己的录音。使用音视频联合输入时，加上与音频起点对齐的 `--video camera.mp4`。视觉问答应使用机器人第一视角画面。

```bash
mkdir -p inputs
curl -fL https://movens-live.github.io/static/videos/tasks/turn-taking-03.mp4 -o inputs/welcome.mp4
ffmpeg -i inputs/welcome.mp4 -vn -ac 1 -ar 16000 inputs/welcome.wav
python infer.py --checkpoint checkpoints/Movens-Live \
  --backbone checkpoints/Qwen2.5-Omni-3B \
  --initial-state checkpoints/Movens-Live/initial_state.npy \
  --audio inputs/welcome.wav --output outputs/demo
```

策略每隔 0.4 秒读取最近 0.6 秒的音频，可选视频以 5 Hz 采样。每轮预测 30 帧，执行前 20 帧，保留后 10 帧作为下一轮的前缀。文件回放时间不能用于测量真机延迟。

- `motion.npy` — 50 Hz 姿态序列，包含 [29 个关节](movens_live/data/joints.py)、根位置 xyz 和四元数 wxyz。前 0.6 秒保持初始姿态。
- `speech.wav` — 24 kHz 回复音轨。传入 `--no-speech` 时跳过合成，输出静音。
- `events.json` — 各时间窗的行为、回复触发和语音播放时间。

## 渲染动作

使用官方 29 自由度 G1 场景。无显示器的 Linux 主机需要安装 EGL 和 OpenGL 并设置 `MUJOCO_GL=egl`。桌面环境可以使用默认图形后端。

```bash
git clone --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_mujoco.git assets/unitree_mujoco
git -C assets/unitree_mujoco sparse-checkout set unitree_robots/g1
git -C assets/unitree_mujoco checkout 1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d
python render.py --motion outputs/demo/motion.npy \
  --scene assets/unitree_mujoco/unitree_robots/g1/scene_29dof.xml \
  --audio outputs/demo/speech.wav --output outputs/demo.mp4
```

若语音长于动作，画面会保持最后一帧直到语音结束。省略 `--audio` 可生成无声视频。

## 训练与评测

先按[数据规范](docs/data.zh-CN.md)准备来源可信的训练与验证会话。启动多卡训练前，检查两份清单并各抽查一个会话。使用 `--limit 0` 可逐个检查。

```bash
python scripts/check_release.py --data data/prepared
torchrun --standalone --nproc_per_node=8 train.py --config configs/train.json \
  --data data/prepared --backbone checkpoints/Qwen2.5-Omni-3B
```

训练在完整会话边界保存检查点。导出时，将 `RUN` 和 `STEP` 换成实际训练目录和已保存的步数，并指定新的输出目录。

```bash
python scripts/export_checkpoint.py --run "$RUN" --checkpoint "$RUN/checkpoints/ckpt_$STEP" \
  --initial-state checkpoints/Movens-Live/initial_state.npy --output outputs/export
python scripts/check_release.py --checkpoint outputs/export
```

验证集评测报告模型损失与交互决策。轨迹评测要求两条序列长度、帧时间和关节顺序一致。两者均用于诊断，不能代替论文基准评测。

```bash
python evaluate.py validation --checkpoint checkpoints/Movens-Live \
  --data data/prepared --backbone checkpoints/Qwen2.5-Omni-3B
python evaluate.py trajectory --prediction outputs/demo/motion.npy --reference reference.npy
```

## 验证范围

安装开发依赖后，执行 `python -m pytest -q` 即可在没有 GPU 和模型权重的环境中运行测试。覆盖缩小版动作分支、损失梯度、采样、会话打包、导出、语音取消与轨迹指标。完整多卡训练、语音生成和物理跟踪仍需单独验证。

## 引用

```bibtex
@misc{ye2026movenslive,
  title  = {Movens-Live: Humanoid Full-Duplex Interaction with Concurrent Speech and Whole-Body Motion},
  author = {Ye, Tinghong and Bu, Wendong and Pang, Xinglei and Li, Zekai and Long, Yujin and Liu, Zhiyuan and Ma, Tao and Li, Juncheng and Xiao, Jun and Zhuang, Yueting and Tang, Siliang},
  year   = {2026},
  url    = {https://movens-live.github.io/}
}
```

## 许可

源代码使用 [Apache 2.0](LICENSE) 许可。第三方归属见 [NOTICE](NOTICE)。基础模型及衍生权重适用[研究许可](https://huggingface.co/Tinghong-Ye66/Movens-Live/blob/main/LICENSE)。机器人模型资源沿用其原始许可。
