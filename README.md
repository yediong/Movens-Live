# Movens-Live

**Humanoid Full-Duplex Interaction with Concurrent Speech and Whole-Body Motion**

Causal audiovisual input drives concurrent speech and 50 Hz whole-body motion. The model shares a frozen Qwen2.5-Omni prefix, uses separate motion and speech tails with gated cross-attention, and writes predicted behavior tokens back into the stream.

## Install

Linux, Python 3.10, CUDA 12.6 and an NVIDIA GPU with BF16 support.

```bash
git clone https://github.com/yediong/Movens-Live.git
cd Movens-Live
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu126
pip install -e '.[render]'
pip install flash-attn==2.7.4.post1 --no-build-isolation
hf download Qwen/Qwen2.5-Omni-3B --local-dir checkpoints/Qwen2.5-Omni-3B
```

The Movens-Live checkpoint is being prepared for Hugging Face. Its directory contains `model.safetensors`, `config.json` and `initial_state.npy`; frozen backbone weights are loaded separately. Dataset and Movens-Duplex benchmark releases will follow.

## Inference

```bash
python infer.py --checkpoint checkpoints/Movens-Live \
  --backbone checkpoints/Qwen2.5-Omni-3B \
  --audio input.wav --video input.mp4 \
  --initial-state checkpoints/Movens-Live/initial_state.npy --output outputs/demo
```

Input is sampled causally in 0.4 s packets with 0.6 s audio context and 5 Hz video. Omit `--video` for audio-only input; use `--no-speech` to skip waveform synthesis. `StreamingPolicy.step()` provides the same packet interface for live integrations.

Outputs: `motion.npy` (50 Hz, 29 joints + root xyz + quaternion wxyz), `speech.wav`, and `events.json`. Joint order is defined in [`joints.py`](movens_live/data/joints.py). File inference replays the media clock; it is not a wall-clock latency benchmark.

## Training and evaluation

```bash
torchrun --standalone --nproc_per_node=8 train.py --config configs/train.json \
  --data data/prepared --backbone checkpoints/Qwen2.5-Omni-3B

python train.py --config configs/train.json --data data/prepared \
  --init checkpoints/Movens-Live --backbone checkpoints/Qwen2.5-Omni-3B

python evaluate.py validation --checkpoint checkpoints/Movens-Live \
  --data data/prepared --backbone checkpoints/Qwen2.5-Omni-3B

python evaluate.py trajectory --prediction outputs/demo/motion.npy --reference reference.npy
```

`--init` starts with checkpoint weights and a fresh optimizer; `--resume` restores a training checkpoint including optimizer, scheduler and random states. Saves occur at completed session boundaries. The motion-only continuation recipe is `configs/finetune_motion.json`; average its action head with the parent using `scripts/average_motion.py --fraction 0.75`. The prepared-session format is specified in [`docs/data.md`](docs/data.md).

Validation reports native losses and interaction decisions. Trajectory evaluation reports physical joint, root, velocity and acceleration errors on equal-length, aligned sequences. These diagnostics are separate from the paper's Movens-Duplex tables.

## Render

Use the 29-DoF G1 assets from [Unitree MuJoCo](https://github.com/unitreerobotics/unitree_mujoco).

```bash
git clone https://github.com/unitreerobotics/unitree_mujoco.git assets/unitree_mujoco
MUJOCO_GL=egl python render.py --motion outputs/demo/motion.npy \
  --scene assets/unitree_mujoco/unitree_robots/g1/scene_29dof.xml \
  --audio outputs/demo/speech.wav --output outputs/demo.mp4
```

Rendering is kinematic playback. A physical robot requires its own tracking controller.

## License

Code: [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for Psi0 and Qwen2.5-Omni attribution. The Qwen2.5-Omni-3B backbone and derived weights are subject to the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/main/LICENSE); robot assets retain their upstream license.
