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

Run the [CPU tests](../evaluation/#run-the-tests) with synthetic inputs. For full scoring, place the benchmark under `data/bench/` with `case_ids.json`, `index/`, `inputs/`, `references/`, `motion/`, `quality/` and `speech/`. Run all commands from the repository root. Use separate environments for motion recognition, the vision-language model, motion quality and speech.

```bash
python evaluation/prepare.py --benchmark data/bench
python evaluation/motion/interaction.py verify --benchmark data/bench
```

### Motion predictions

For each session, save `predictions/<case_id>.npz` with `qpos_36` of shape `[T, 36]`, scalar `fps` and the string `layout="xyz_wxyz_native29"`. Each frame contains root XYZ, a unit WXYZ quaternion and the [29 native joint angles](../evaluation/motion/joints.py). At 50 Hz, `T` must equal `motion_frames_50hz`, including listening time. The offline demo adds 30 initial frames, so its output needs different timing.

Use [CausalInput](../evaluation/motion/causal_input.py) at each decision time. Motion time starts at the initial pose. At 0.4 s the model can access the first 0.6 s of microphone audio. For audio-only inference, ignore released text.

### Motion interaction

Use Linux, CUDA PyTorch and OSMesa. Set `QWEN_PYTHON` to the Python executable in a separate environment with matching PyTorch and torchvision builds. The importer also accepts one absolute HFD pose array per session with `--format hfd-abs-npy --fps 50`.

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

The summary is written to `runs/motion/report/paper_motion.csv`. Use `--gpus 0,1` to split work across two GPUs.

### Motion quality

To check the predictions on CPU, install NumPy and SciPy. The packer reads all 1,024 streams and extracts 2,112 fixed windows from 1,010 sessions at 30 Hz.

```bash
python scripts/evaluate.py motion-quality --benchmark data/bench \
  --source predictions --output runs/quality --pack-only
```

For scoring, use Git and Python 3.10 with PyTorch 2.7.1 for CUDA 12.8. Reserve at least 15 GB for evaluator weights. The [launcher](../evaluation/quality/tools/run_official_batched.py) splits forward kinematics into groups of 16 while preserving the retrieval batch size of 32.

```bash
python -m pip install -r evaluation/quality/requirements.txt
python evaluation/fetch_dependencies.py quality
python evaluation/quality/download_assets.py --output checkpoints/bench/quality \
  --config checkpoints/bench/quality.json
python scripts/evaluate.py motion-quality --benchmark data/bench --source predictions \
  --output runs/quality --assets checkpoints/bench/quality.json --device cuda
```

`runs/quality/paper_quality.json` already reports FID and C-Slide in the units used in the paper.

### Speech

Use Python 3.12 with CUDA builds of torch 2.8.0, torchaudio 2.8.0 and torchvision 0.23.0. Choose `CASE_ID` from `data/bench/index/test.jsonl`. The [example](../evaluation/speech/example.py) exercises the input clock with silent output.

```bash
python -m pip install -r evaluation/speech/upstream/requirements-core.lock \
  -r evaluation/speech/upstream/requirements-speech-quality.lock
python evaluation/speech/example.py --benchmark data/bench --case "$CASE_ID"
```

Call `play` once per session with `outputs/speech/<case_id>/` and your model callback. Pass generated PCM, sample rate, availability time, input cutoff, intended text and turn completion to `stream.output`. Report native stops with `stream.native_stop`. Keep the resulting `results.json`, `assistant_audio.wav`, `dynamic_input.wav` and `status.json`. Paths in the [configuration](../evaluation/speech/config.example.json) are relative to that file. Check the recordings locally before scoring.

```bash
python evaluation/speech/run_evaluation.py --config evaluation/speech/config.example.json --stage check
```

Full scoring can send audio and text to a paid external judge. Only proceed with permission to share the inputs. Set `DASHSCOPE_API_KEY`, `QWEN_BASE_URL` and `QWEN_MODEL` in `~/.config/hfd-eval/qwen.env`. Set `BUDGET_CNY` to your spending limit in CNY. Keep the run directory when resuming.

```bash
python evaluation/speech/upstream/tools/fetch_locked_assets.py --group all
python evaluation/speech/run_evaluation.py --config evaluation/speech/config.example.json \
  --stage all --api-budget-cny "$BUDGET_CNY"
python evaluation/paper_table.py speech runs/bench/speech/candidate/scores/per_event.jsonl \
  --benchmark data/bench > runs/bench/speech/paper_speech.json
```

Speech quality and exclusions are recorded under `runs/bench/speech/`, starting with `summary.json`.

### Reporting

Each interaction track reports 14 values. Stop latency is the median observed delay in seconds. Motion rates count unresolved applicable events at the adverse endpoint. Speech rates use observed outcomes after the exclusion rules. Report denominators and missing counts alongside percentages.
