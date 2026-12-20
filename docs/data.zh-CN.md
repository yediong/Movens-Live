# 数据与评测

[English](data.md) &emsp; [返回项目说明](README.zh-CN.md)

## Movens-Duplex

在代码仓库根目录使用 Hugging Face 命令行工具，先读取一条验证样本。

```bash
hf download Tinghong-Ye66/Movens-Duplex --repo-type dataset --local-dir data/duplex \
  --include 'prepare.py' 'sessions/val-*.jsonl.gz'
python data/duplex/prepare.py example --split val
```

[公开数据集](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex)提供 258,045 条训练会话和 512 条验证会话的标注及素材索引。

- 按[数据集说明](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex#restore-the-assets)恢复[音视频素材](https://huggingface.co/datasets/Tinghong-Ye22/data_vqa_all_1025/tree/a6c1b2c23bf82219c7c39b4285fb9cb90d7577b5/assets)。完整解压约需 78 GB，另需预留压缩包缓存空间。
- [会话加载器](https://huggingface.co/datasets/Tinghong-Ye22/data_vqa_pipeline_1025/tree/ea23de1ebf62e547b04d87cec81126e38a45ce8d)可读取本地 SQLite 索引。回放还需申请[原始动作和指令音频](https://huggingface.co/datasets/Tinghong-Ye22/hfd_data)。

## 训练张量

训练和验证读取按时间排列的 `.pt` 会话。公开包未包含特征缓存和从标注生成训练张量的完整流程。`--data` 指向下列目录。只加载可信来源的张量文件。

```text
data/prepared/
  train.jsonl
  val.jsonl
  train/0000.pt
  val/0000.pt
```

清单每行是一个会话。`id` 应与会话中的 `source_id` 一致。`path` 为数据目录内的相对路径。`steps` 是动作帧数。

```json
{"id":"session-0000","path":"train/0000.pt","steps":649}
```

| 会话字段 | 约定 |
|---|---|
| `source_id`、`source_modality` | 唯一来源标识，模态为 `speech_visual_qa` |
| `steps` | 以 50 Hz 排列的动作监督帧，`step_index` 从零开始 |
| `speech_packets` | 每 20 帧对应一个音视频包，包含输入特征、`reply_label` 和 `answer_target` |
| `action_idle_steps`、`action_listen_steps`、`action_motion_steps` | 按状态统计的帧数，与实际帧数相符。会话中应同时有聆听和动作帧 |
| `idle_steps`、`listen_steps`、`motion_steps` | 按状态统计的包数 |
| `interaction_mode` | 会话交互类型 |

每帧包含 `actions[30,40]`、`states[1,40]`、`actions_mask[30,40]`、`raw_actions[30,40]`、`smoothness_context_actions[2,40]`、`progress`、`future_progress[30,5]` 和 `action_control_labels[30]`。`phase` 使用字符串 `listen`、`motion`、`idle`，`control_label` 分别为 0、1、2。每帧保留 `source_id`、`frame_id`、`semantic_frame_id`、`semantic_window_index`、`action_substep`、`motion_duration_target_seconds` 和 `motion_duration_target_mask`。

每个包的首帧将 `update_semantic_cache` 设为真，并提供 `stream_input_ids`、`stream_attention_mask`、`stream_input_features` 和 `stream_feature_attention_mask`。音频处理见[流式输入](../movens_live/data/streaming_audio.py)，视觉编码使用两帧一组的 224 × 224 画面。完整训练另需指令历史和交互事件监督。动作表示见[姿态转换](../movens_live/data/motion_repr40.py)，归一化范围见[训练配置](../configs/train.json)。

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

### 动作质量

每个会话准备一个 `predictions/<case_id>.npz`，保留聆听时段。文件包含按 G1 原生关节顺序排列的 `qpos_36`、帧率 `fps` 和布局 `layout="xyz_wxyz_native29"`。关节顺序、时序及另一种 NPY 输入格式见[评测说明](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench/blob/main/EVALUATION.md)。

```bash
hf download Tinghong-Ye66/Movens-Duplex-Bench --repo-type dataset --local-dir data/bench
python scripts/evaluate.py motion-quality --benchmark data/bench \
  --source predictions --output outputs/quality --pack-only
```

这条命令在 CPU 上调用评测集的打包程序，读入 1,024 条完整轨迹，从其中 1,010 条提取 2,112 个固定窗口。正式评分需要切换到动作质量评测环境，按说明[下载评测权重](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench/blob/main/EVALUATION.md#motion-quality)，再将 `--pack-only` 换成 `--assets data/bench/weights/quality.json`。输出的 `paper_quality.json` 已按论文单位换算。

[语音评测](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench/blob/main/EVALUATION.md#speech-evaluation)使用独立环境。完整评分可能将音频和文本发送到付费服务。只检查本地录制文件时使用 `--stage check`。
