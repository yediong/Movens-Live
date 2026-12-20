# 运行 Movens-Live

[返回项目说明](README.zh-CN.md) &emsp; [数据与评测](data.zh-CN.md)

<a id="sample"></a>

## 示例音频

使用 FFmpeg 从[欢迎动作演示](https://movens-live.github.io/?task=turn-taking&clip=03#tasks)提取指令音频。在同一目录执行主页中的推理命令。

```bash
mkdir -p inputs
curl -fL https://movens-live.github.io/static/videos/tasks/turn-taking-03.mp4 -o inputs/welcome.mp4
ffmpeg -i inputs/welcome.mp4 -vn -ac 1 -ar 16000 input.wav
```

使用 `--no-speech` 可跳过语音合成。视觉问答需要与音频同步的相机画面。

## 输出格式

- `motion.npy` — 50 Hz，[29 个关节角](../movens_live/data/joints.py)、根位置（xyz）和朝向四元数（wxyz）。前 0.6 秒保持初始姿态。
- `speech.wav` — 24 kHz 的机器人回复音轨。
- `events.json` — 各时间窗的行为决策、回复触发和播放时间。

每 0.4 秒更新一次，输入最近 0.6 秒的音频和可选的 5 Hz 视频。每轮执行 20 帧，保留 10 帧作为下一轮的前缀。文件回放按媒体时间推进。

<a id="scene"></a>

## G1 场景

```bash
git clone --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_mujoco.git assets/unitree_mujoco
git -C assets/unitree_mujoco sparse-checkout set unitree_robots/g1
git -C assets/unitree_mujoco checkout 1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d
```

无显示器的 Linux 主机需安装 EGL 和 OpenGL，并执行 `export MUJOCO_GL=egl`。省略 `--audio` 可生成无声视频。真机部署需另配跟踪控制器。

<a id="sim2sim"></a>

## G1 闭环仿真

Movens-Live 按原始时间顺序读取录音和可选的同步视频。控制器以 50 Hz 跟踪预测动作，MuJoCo 以 200 Hz 更新机器人状态。每次预测使用仿真中的最新姿态，视频画面来自原始录制。

### 配置控制器

需要 Linux、NVIDIA 显卡、Git LFS、`uv` 和 [SONIC 编译依赖](https://nvlabs.github.io/GR00T-WholeBodyControl/getting_started/installation_deploy.html)。在 Movens-Live 根目录激活项目环境后执行以下命令。仿真器使用独立的 Python 环境。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://github.com/NVlabs/GR00T-WholeBodyControl.git assets/controller
cd assets/controller
GIT_LFS_SKIP_SMUDGE=1 git checkout 0e35637c34cb0296658b744735f63c5fdbd4ca62
git lfs pull --include="gear_sonic/data/robot_model/model_data/g1/**,gear_sonic_deploy/thirdparty/**"
python download_from_hf.py --no-planner
bash install_scripts/install_mujoco_sim.sh
uv pip install --python .venv_sim/bin/python pyzmq
cd gear_sonic_deploy
source scripts/setup_env.sh
just build
cd ../../..
```

准备[示例音频](#sample)或自己的录音，然后运行[仿真命令](README.zh-CN.md#6-仿真部署)。已有控制器时，可用 `--controller-root` 指定其根目录，用 `--sim-python` 指定仿真环境的 Python 解释器。新开终端后，先在控制器的 `gear_sonic_deploy` 目录执行 `source scripts/setup_env.sh`，再回到项目根目录。

脚本在本机启动仿真器和控制器，使用回环接口和 DDS 域 0。每台主机同时运行一个实例。

### 仿真输出

- `motion.npy` 和 `time.npy` 分别保存 50 Hz 的仿真实测姿态和对应的时间戳，单位为秒。
- `windows.npz` 保存每轮推理的实测姿态 `feedback`、30 帧预测动作 `prediction`、采样时间 `feedback_time` 和发送时间 `sent_time`。
- `events.json` 记录行为决策和控制器收到的各个动作包的起始帧号，每包推进 20 帧。

<a id="sim-render"></a>

### 渲染仿真动作

先下载 [G1 场景](#scene)。使用 `input.wav` 可听到原始指令，换成 `outputs/sim2sim/speech.wav` 可听到机器人的回复。

```bash
python scripts/render.py --motion outputs/sim2sim/motion.npy \
  --scene assets/unitree_mujoco/unitree_robots/g1/scene_29dof.xml \
  --audio input.wav --output outputs/sim2sim.mp4
```

<a id="export"></a>

## 导出推理权重

训练从基础模型开始，优化器从零初始化。参考配置使用八张 80 GB 的 A800。将 `RUN` 指向含有 `run_config.json` 的训练目录，`STEP` 设为已保存的步数，导出时使用新目录。

```bash
python scripts/export_checkpoint.py --run "$RUN" --checkpoint "$RUN/checkpoints/ckpt_$STEP" \
  --initial-state checkpoints/Movens-Live/initial_state.npy --output outputs/export
python scripts/check_release.py --checkpoint outputs/export
```

## 固定模型版本

```bash
hf download Qwen/Qwen2.5-Omni-3B --revision f75b40e3da2003cdd6e1829b1f420ca70797c34e --local-dir checkpoints/Qwen2.5-Omni-3B
hf download Tinghong-Ye66/Movens-Live --revision f0369fce2c8d305f2a6672c7f79ff2df28e636b1 --local-dir checkpoints/Movens-Live
python scripts/check_release.py --checkpoint checkpoints/Movens-Live
```

## 环境检查

编译 FlashAttention 需要 CUDA 工具包和 C++ 编译器。显卡检查会执行一次注意力运算。单元测试只需 CPU，无需下载权重。

```bash
python scripts/check_release.py --gpu
python scripts/check_release.py --data data/prepared
python -m pip install -e '.[dev]'
python -m pytest -q
```

测试覆盖缩小版动作分支、会话打包、权重导出、采样及轨迹指标。论文指标使用[评测基准中的评分程序](data.zh-CN.md#benchmark)。公开权重在论文实验结束后更新过。
