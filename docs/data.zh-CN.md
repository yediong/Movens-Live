# 预处理会话

[English](data.md) &emsp; [返回项目说明](../README.zh-CN.md)

训练和验证均读取按时间排列的完整会话。两份清单的来源不能重叠。只加载可信的 `torch.save` 文件，反序列化会执行其中的对象还原逻辑。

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

检查覆盖清单、抽取的会话结构、时序和张量形状。测试代码中的合成样本只用于检查接口。原始语料、语料处理流水线和完整评测资源尚未随仓库发布。
