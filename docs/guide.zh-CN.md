# 运行 Movens-Live

[返回项目说明](../README.zh-CN.md) &emsp; [会话格式](data.zh-CN.md)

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

测试覆盖缩小版动作分支、会话打包、权重导出、采样及轨迹指标。完整复现论文表格仍需原始检查点、数据集和基准评测资源。
