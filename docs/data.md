# Prepared sessions

The loader consumes full, ordered sessions. Splits are source-disjoint; a session must not appear in both manifests.

```text
data/prepared/
  train.jsonl
  val.jsonl
  train/0000.pt
  val/0000.pt
```

Each manifest row contains the session ID, relative tensor path and number of dense action steps:

```json
{"id":"session-0000","path":"train/0000.pt","steps":649}
```

Each `.pt` is a dictionary saved with `torch.save`. Load only trusted session files.

| Field | Content |
|---|---|
| `source_id`, `source_modality` | Unique ID and `speech_visual_qa` |
| `steps` | Dense 50 Hz supervision, ordered by `step_index` |
| `speech_packets` | One audiovisual packet per 20 action frames |
| `action_idle_steps`, `action_listen_steps`, `action_motion_steps` | Frame counts summing to `len(steps)` |
| `idle_steps`, `listen_steps`, `motion_steps` | Corresponding semantic packet counts |
| `interaction_mode` | Session interaction category |

Each action step contains normalized `actions[30,40]`, `states[1,40]`, `actions_mask[30,40]`, physical `raw_actions[30,40]`, `smoothness_context_actions[2,40]`, `future_progress[30,5]`, and per-frame `action_control_labels[30]`. `phase` and `control_label` encode listen=0, motion=1, idle=2. `update_semantic_cache`, `semantic_window_index`, `action_substep`, `frame_id` and `step_index` align action supervision to packets. Duration, instruction-recency and interaction-event targets remain in the session for their respective auxiliary losses.

Packets contain the causal audio features and visual frame-pair features used by the model, plus `reply_label` and `answer_target`. Audio features are produced by `prepare_qwen_streaming_audio_window`; video uses `PairEncoder` at 224×224, two frames per pair. Root40 conversion and normalization are defined in `motion_repr40.py` and `configs/train.json`. Temporal overlap is 10 frames; the previous prediction supplies it during inference.

The corpus-specific preparation and benchmark assets will accompany the dataset release. No training data or benchmark sessions are bundled here.
