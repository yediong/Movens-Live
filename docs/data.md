# Data and evaluation

[简体中文](data.zh-CN.md) &emsp; [Back to the project](../README.md)

## Movens-Duplex

Read a validation session from the repository root with the Hugging Face CLI.

```bash
hf download Tinghong-Ye66/Movens-Duplex --repo-type dataset --local-dir data/duplex \
  --include 'prepare.py' 'sessions/val-*.jsonl.gz'
python data/duplex/prepare.py example --split val
```

The public release contains 258,045 training and 512 validation sessions.

## Training tensors

Follow the [installation and model download instructions](../README.md#1-install), install FFmpeg and request access to the [source motions and instruction recordings](https://huggingface.co/datasets/Tinghong-Ye22/hfd_data). Preparation runs on CPU with Python 3.11 or 3.12 and uses only the processor files from the backbone.

Start with one training session and one validation session.

```bash
python -m pip install -e '.[prepare]'
hf auth login
python scripts/prepare_data.py --limit 1 --output data/sample
python scripts/check_release.py --data data/sample --limit 0
```

The [preparation script](../scripts/prepare_data.py) downloads annotations and the required media shards. It uses the [session replay loader](https://huggingface.co/datasets/Tinghong-Ye22/data_vqa_pipeline_1025/tree/ea23de1ebf62e547b04d87cec81126e38a45ce8d) to reconstruct motion and microphone audio, then applies the training transforms. The first run also builds motion indexes. To reuse extracted media, set `--work` to the directory containing `dataset/`.

Check disk space before preparing both splits. The extracted media alone takes about 78 GB. Allow additional space for download caches, source motion and tensors. The two sample tensor files measured about 42 MiB and 93 MiB. A full export requires multiple terabytes. Repeating the command reuses completed sessions. Choose a new output directory when changing the processor or normalization settings.

```bash
python scripts/prepare_data.py --all --output data/prepared
```

Training and validation read the following directory.

```text
data/prepared/
  train.jsonl
  val.jsonl
  train/<prefix>/<id>.pt
  val/<prefix>/<id>.pt
```

Each manifest row specifies a session ID, the relative tensor path and the number of dense action steps.

`<prefix>` is the first two characters of the session ID.

Each `.pt` is a dictionary saved with `torch.save`. Only load trusted files. Deserialization uses Python pickle. Each ID must match `source_id`, and every session needs both listening and motion frames.

| Field | Content |
|---|---|
| `source_id`, `source_modality` | Unique ID and `speech_visual_qa` |
| `steps` | Dense 50 Hz supervision, ordered by `step_index` |
| `speech_packets` | One audiovisual packet per 20 action frames |
| `action_idle_steps`, `action_listen_steps`, `action_motion_steps` | Frame counts summing to `len(steps)` |
| `idle_steps`, `listen_steps`, `motion_steps` | Corresponding semantic packet counts |
| `interaction_mode` | Session interaction category |

Each action step contains normalized `actions[30,40]`, `states[1,40]`, `actions_mask[30,40]`, physical `raw_actions[30,40]`, `smoothness_context_actions[2,40]`, `future_progress[30,5]`, and per-frame `action_control_labels[30]`. The string `phase` takes the values `listen`, `motion` and `idle`. Their numeric `control_label` values are 0, 1 and 2 respectively. `update_semantic_cache`, `semantic_window_index`, `action_substep`, `frame_id` and `step_index` align action supervision to packets. Duration, instruction-recency and interaction-event targets remain in the session for their respective auxiliary losses.

Include `source_id`, `semantic_frame_id`, `progress`, `motion_duration_target_seconds` and `motion_duration_target_mask` on each step. The first step of each packet has `action_substep=0`, updates the semantic cache and includes `stream_input_ids`, `stream_attention_mask`, `stream_input_features` and `stream_feature_attention_mask`.

Packets contain audio features, available camera frames, `reply_label` and `answer_target`. The training loader samples the latest visible frame from 5 fps clips on an 8 Hz clock. It stores 224×224 RGB frames for the visual encoder to process in pairs. Reply targets stay out of the microphone input. Root40 conversion and normalization are defined in `motion_repr40.py` and `configs/train.json`. During inference the previous prediction supplies the 10 overlapping frames.

Run `python scripts/check_release.py --data data/prepared --limit 0` to check both manifests, session structure, time indices and tensor shapes.

<a id="benchmark"></a>

## Movens-Duplex Bench

[Download a single interaction](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench) with its microphone clips, camera video and initial G1 pose. The example is in Chinese. Use the `language` field in `index/test.jsonl` to select a language.

```bash
hf download Tinghong-Ye66/Movens-Duplex-Bench prepare.py index/test.jsonl inputs/part-00.tar \
  --repo-type dataset --local-dir data/bench
python data/bench/prepare.py --case test-en-0000
```

Open `data/bench/speech/test-en-0000/video.mp4` to preview the scene. For other cases, download both `archive` and `video_archive` when they differ. For adaptive speech evaluation, use the benchmark scheduler. A prerecorded clip cannot reproduce interruptions that depend on the robot’s reply.

### Benchmark timing

Motion time starts at the initial pose. At 0.4 s of motion, the model has heard the first 0.6 s of microphone audio. Use the [input clock](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench/blob/main/motion/causal_input.py) to feed the model and return exactly `motion_frames_50hz` frames, including the listening periods. The offline demo prepends 30 frames of the initial pose, so its `motion.npy` cannot go directly to the scorer.

### Motion quality

Supply one full `predictions/<case_id>.npz` per session, including listening periods. Each file contains `qpos_36` in native G1 order, `fps` and `layout="xyz_wxyz_native29"`. See the [prediction formats and scoring environments](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench/blob/main/EVALUATION.md) for joint order, timing and the alternate NPY format.

```bash
hf download Tinghong-Ye66/Movens-Duplex-Bench --repo-type dataset --local-dir data/bench
python scripts/evaluate.py motion-quality --benchmark data/bench \
  --source predictions --output outputs/quality --pack-only
```

This runs the benchmark packer on 1,024 streams. It prepares 2,112 windows from 1,010 sessions on CPU. To compute scores, use the benchmark’s motion quality environment and replace `--pack-only` with `--assets data/bench/weights/quality.json` after downloading the [evaluator weights](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench/blob/main/EVALUATION.md#motion-quality). The benchmark writes `paper_quality.json` in paper units.

The [speech evaluation](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench/blob/main/EVALUATION.md#speech-evaluation) uses a separate environment. The full run can send audio and text to a paid judge. Use `--stage check` to validate recordings locally.
