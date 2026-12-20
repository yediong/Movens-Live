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

先从[评测集](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench)下载一段中文交互，包含麦克风录音、相机视频和 G1 初始姿态。语种以 `index/test.jsonl` 中的 `language` 为准。

```bash
hf download Tinghong-Ye66/Movens-Duplex-Bench prepare.py index/test.jsonl inputs/part-00.tar \
  --repo-type dataset --local-dir data/bench
python data/bench/prepare.py --case test-en-0000
```

打开 `data/bench/speech/test-en-0000/video.mp4` 预览。更换样本时，如果 `archive` 和 `video_archive` 不同，两个文件都要下载。语音评测请使用随附的调度器，部分打断时机取决于机器人实际播放的回复。

### 评测时间轴

动作评测从初始姿态开始计时。动作时间为 0.4 秒时，模型可使用麦克风前 0.6 秒的录音。按[输入时钟](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench/blob/main/motion/causal_input.py)逐步提供音频，每条轨迹保留恰好 `motion_frames_50hz` 帧，包含聆听阶段。离线演示脚本会在开头写入 30 帧初始姿态，生成的 `motion.npy` 不能直接交给评分脚本。

### 动作质量

每个会话准备一个 `predictions/<case_id>.npz`，保留聆听时段。文件包含按 G1 原生关节顺序排列的 `qpos_36`、帧率 `fps` 和布局 `layout="xyz_wxyz_native29"`。关节顺序、时序及另一种 NPY 输入格式见[评测说明](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench/blob/main/EVALUATION.md)。

```bash
hf download Tinghong-Ye66/Movens-Duplex-Bench --repo-type dataset --local-dir data/bench
python scripts/evaluate.py motion-quality --benchmark data/bench \
  --source predictions --output outputs/quality --pack-only
```

这条命令在 CPU 上调用评测集的打包程序，读入 1,024 条完整轨迹，从其中 1,010 条提取 2,112 个固定窗口。正式评分需要切换到动作质量评测环境，按说明[下载评测权重](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench/blob/main/EVALUATION.md#motion-quality)，再将 `--pack-only` 换成 `--assets data/bench/weights/quality.json`。输出的 `paper_quality.json` 已按论文单位换算。

[语音评测](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench/blob/main/EVALUATION.md#speech-evaluation)使用独立环境。完整评分可能将音频和文本发送到付费服务。只检查本地录制文件时使用 `--stage check`。
