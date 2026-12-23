# 数据与评测

[English](data.md) &emsp; [返回项目说明](README.zh-CN.md)

## Movens-Duplex

在代码仓库根目录使用 Hugging Face 命令行工具，先读取一条验证样本。

```bash
hf download Tinghong-Ye66/Movens-Duplex --repo-type dataset --local-dir data/duplex \
  --include 'prepare.py' 'sessions/val-*.jsonl.gz'
python data/duplex/prepare.py example --split val
```

公开版包含 258,045 条训练会话和 512 条验证会话。

## 训练张量

先按[安装和模型下载说明](README.zh-CN.md#1-安装)准备环境和基础模型，安装 FFmpeg，并申请[原始动作与指令录音](https://huggingface.co/datasets/Tinghong-Ye22/hfd_data)的访问权限。预处理使用 Python 3.11 或 3.12，支持在 CPU 上运行。基础模型只需用到处理器文件。

先各取一条训练和验证会话，检查整个数据流程。

```bash
python -m pip install -e '.[prepare]'
hf auth login
python scripts/prepare_data.py --limit 1 --output data/sample
python scripts/check_release.py --data data/sample --limit 0
```

[预处理脚本](../scripts/prepare_data.py)下载标注和所需的音视频分片，调用[会话重放程序](https://huggingface.co/datasets/Tinghong-Ye22/data_vqa_pipeline_1025/tree/ea23de1ebf62e547b04d87cec81126e38a45ce8d)还原动作和麦克风信号，再按训练配置生成张量。首次运行还会建立动作索引。下载和解压的素材可重复使用。若已有解压的音视频，可用 `--work` 指向包含 `dataset/` 的工作目录。

全量转换前请先估算磁盘空间。音视频素材解压后约 78 GB，下载缓存、原始动作和输出张量另计。两条实测样本的张量文件约为 42 MiB 和 93 MiB。全量输出需要多 TB 空间。使用相同配置和输出目录重跑可复用已生成的会话。更换处理器或归一化参数时请另选输出目录。

```bash
python scripts/prepare_data.py --all --output data/prepared
```

训练和验证从下列目录读取会话。只加载可信来源的张量文件。

```text
data/prepared/
  train.jsonl
  val.jsonl
  train/<prefix>/<id>.pt
  val/<prefix>/<id>.pt
```

清单每行是一个会话。`id` 应与会话中的 `source_id` 一致。`path` 为数据目录内的相对路径。`steps` 是动作帧数。

`<prefix>` 是会话 ID 的前两个字符。

| 会话字段 | 约定 |
|---|---|
| `source_id`、`source_modality` | 唯一来源标识，模态为 `speech_visual_qa` |
| `steps` | 以 50 Hz 排列的动作监督帧，`step_index` 从零开始 |
| `speech_packets` | 每 20 帧对应一个音视频包，包含输入特征、`reply_label` 和 `answer_target` |
| `action_idle_steps`、`action_listen_steps`、`action_motion_steps` | 按状态统计的帧数，与实际帧数相符。会话中应同时有聆听和动作帧 |
| `idle_steps`、`listen_steps`、`motion_steps` | 按状态统计的包数 |
| `interaction_mode` | 会话交互类型 |

每帧包含 `actions[30,40]`、`states[1,40]`、`actions_mask[30,40]`、`raw_actions[30,40]`、`smoothness_context_actions[2,40]`、`progress`、`future_progress[30,5]` 和 `action_control_labels[30]`。`phase` 使用字符串 `listen`、`motion`、`idle`，`control_label` 分别为 0、1、2。每帧保留 `source_id`、`frame_id`、`semantic_frame_id`、`semantic_window_index`、`action_substep`、`motion_duration_target_seconds` 和 `motion_duration_target_mask`。

每个包的首帧将 `update_semantic_cache` 设为真，并提供 `stream_input_ids`、`stream_attention_mask`、`stream_input_features` 和 `stream_feature_attention_mask`。音频处理见[流式输入](../movens_live/data/streaming_audio.py)，训练加载器按 8 Hz 的时钟从 5 fps 素材中选取当时可见的画面，保存 224 × 224 的原始帧。训练时视觉编码器每两帧一组。机器人回答仅用于监督，不混入麦克风输入。动作表示见[姿态转换](../movens_live/data/motion_repr40.py)，归一化范围见[训练配置](../configs/train.json)。

```bash
python scripts/check_release.py --data data/prepared --limit 0
```

检查内容包括会话清单、时序和张量形状。

<a id="benchmark"></a>

## Movens-Duplex Bench

可先用合成输入运行 [CPU 测试](../evaluation/#run-the-tests)。完整评分需要将评测包放在 `data/bench/` 下，包含 `case_ids.json`、`index/`、`inputs/`、`references/`、`motion/`、`quality/` 和 `speech/`。以下命令均在仓库根目录执行。动作识别、视觉语言模型、动作质量和语音评测分别使用独立环境。

```bash
python evaluation/prepare.py --benchmark data/bench
python evaluation/motion/interaction.py verify --benchmark data/bench
```

### 动作预测

每个会话保存为 `predictions/<case_id>.npz`，包含形状为 `[T, 36]` 的 `qpos_36`、标量 `fps` 和字符串 `layout="xyz_wxyz_native29"`。每帧依次为根节点位置 XYZ、单位四元数 WXYZ 和 [29 个原生关节角](../evaluation/motion/joints.py)。在 50 Hz 下，`T` 必须等于 `motion_frames_50hz`，并保留聆听时段。离线演示输出额外包含 30 帧初始姿态，不能直接用于评分。

每次决策时通过 [CausalInput](../evaluation/motion/causal_input.py) 读取已到达的输入。动作时间从初始姿态开始，0.4 秒时可读取麦克风前 0.6 秒的音频。纯音频推理应忽略文本。

### 动作交互

使用 Linux、支持 CUDA 的 PyTorch 和 OSMesa。将 `QWEN_PYTHON` 设为独立环境中 Python 的绝对路径，该环境需安装相互匹配的 PyTorch 和 torchvision。若每个会话保存为 HFD 绝对姿态数组，导入时使用 `--format hfd-abs-npy --fps 50`。

```bash
python -m pip install -r evaluation/motion/requirements-eval.txt
"$QWEN_PYTHON" -m pip install -r evaluation/motion/requirements-qwen.txt
python evaluation/fetch_dependencies.py motion
python evaluation/motion/download_assets.py qwen --output checkpoints/bench/qwen
python evaluation/motion/interaction.py init --benchmark data/bench --run runs/motion \
  --model candidate --qwen-path checkpoints/bench/qwen --qwen-python "$QWEN_PYTHON"
python evaluation/motion/interaction.py import --run runs/motion \
  --source predictions --format native-qpos-npz
python evaluation/motion/interaction.py evaluate --run runs/motion --gpus 0
```

结果写入 `runs/motion/report/paper_motion.csv`。使用两张显卡时可指定 `--gpus 0,1`。

### 动作质量

在 CPU 上安装 NumPy 和 SciPy 后，可先检查预测轨迹。打包程序读取全部 1,024 条轨迹，从其中 1,010 个会话按 30 Hz 提取 2,112 个固定窗口。

```bash
python scripts/evaluate.py motion-quality --benchmark data/bench \
  --source predictions --output runs/quality --pack-only
```

正式评分使用 Git、Python 3.10 和针对 CUDA 12.8 的 PyTorch 2.7.1，评测权重需至少 15 GB 空间。[评分程序](../evaluation/quality/tools/run_official_batched.py) 每次对 16 个样本做正向运动学计算，检索仍按每批 32 个样本执行。

```bash
python -m pip install -r evaluation/quality/requirements.txt
python evaluation/fetch_dependencies.py quality
python evaluation/quality/download_assets.py --output checkpoints/bench/quality \
  --config checkpoints/bench/quality.json
python scripts/evaluate.py motion-quality --benchmark data/bench --source predictions \
  --output runs/quality --assets checkpoints/bench/quality.json --device cuda
```

`runs/quality/paper_quality.json` 中的 FID 和 C-Slide 已按论文单位换算。

### 语音评测

使用 Python 3.12，安装支持 CUDA 的 torch 2.8.0、torchaudio 2.8.0 和 torchvision 0.23.0。从 `data/bench/index/test.jsonl` 选择 `CASE_ID`。[示例](../evaluation/speech/example.py) 使用静音输出检查输入时序。

```bash
python -m pip install -r evaluation/speech/upstream/requirements-core.lock \
  -r evaluation/speech/upstream/requirements-speech-quality.lock
python evaluation/speech/example.py --benchmark data/bench --case "$CASE_ID"
```

逐个会话调用 `play`，传入 `outputs/speech/<case_id>/` 和模型回调。用 `stream.output` 提交音频、采样率、可用时间、已消费的输入截止时间、预期文本和话轮结束标记。模型主动停止时调用 `stream.native_stop`。保留生成的 `results.json`、`assistant_audio.wav`、`dynamic_input.wav` 和 `status.json`。[配置文件](../evaluation/speech/config.example.json) 中的相对路径以文件所在目录为准。先在本地检查录制结果。

```bash
python evaluation/speech/run_evaluation.py --config evaluation/speech/config.example.json --stage check
```

完整评分可能将音频和文本发送至付费外部服务。请确认有权发送这些输入。在 `~/.config/hfd-eval/qwen.env` 中设置 `DASHSCOPE_API_KEY`、`QWEN_BASE_URL` 和 `QWEN_MODEL`，并用 `BUDGET_CNY` 指定人民币预算上限。续跑时保留原运行目录。

```bash
python evaluation/speech/upstream/tools/fetch_locked_assets.py --group all
python evaluation/speech/run_evaluation.py --config evaluation/speech/config.example.json \
  --stage all --api-budget-cny "$BUDGET_CNY"
python evaluation/paper_table.py speech runs/bench/speech/candidate/scores/per_event.jsonl \
  --benchmark data/bench > runs/bench/speech/paper_speech.json
```

语音质量结果和排除记录见 `runs/bench/speech/` 下的 `summary.json` 及明细文件。

### 结果汇总

动作与语音交互各汇总 14 项结果。停止延迟取已观测延迟的中位数，单位为秒。动作比率将适用但未判定的事件按不利结果计入，语音比率按排除规则处理后使用已观测结果。报告百分比时一并列出分母与缺失数。
