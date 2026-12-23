# Movens-Duplex Bench

[Evaluation guide](../docs/data.md#benchmark) &emsp; [中文评测指南](../docs/data.zh-CN.md#benchmark)

| Track | Input | Output |
| --- | --- | --- |
| [Motion interaction](motion/interaction.py) | Full G1 trajectories | Interaction rates and stop latency across six tasks |
| [Motion quality](quality/score.py) | Full G1 trajectories | 14 motion metrics over 2,112 windows |
| [Speech](speech/run_evaluation.py) | Native recordings and playback times | Interaction rates, stop latency, answer accuracy and speech quality |

[Report interaction metrics](paper_table.py) from per-event results. Full scoring requires the benchmark inputs, reference annotations and evaluator models.

## Run the tests

From the repository root, use Python 3.12 on Linux or macOS. The tests use synthetic inputs and run on CPU without benchmark files, model weights or API keys.

```bash
python -m pip install pytest numpy scipy torch soundfile
python -m pytest -q evaluation
```

## Dependencies

The [motion setup script](fetch_dependencies.py) retrieves the selected runtime files from [HFD Motion Interaction](https://huggingface.co/datasets/starstone3/HFD-Motion-Interaction-Eval) and [HFD Motion Quality](https://huggingface.co/datasets/starstone3/HFD-Motion-Quality-Eval). The [speech asset list](speech/upstream/docs/release/asset_lock.json) specifies the model and source revisions. Third-party dependencies retain their respective licenses.
