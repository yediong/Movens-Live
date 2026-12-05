# Movens-Live

**Humanoid Full-Duplex Interaction with Concurrent Speech and Whole-Body Motion**

Causal audiovisual input drives concurrent speech and 50 Hz whole-body motion. The model shares a frozen Qwen2.5-Omni prefix, uses separate motion and speech tails with gated cross-attention, and writes predicted behavior tokens back into the stream.

## Environment

Linux x86_64, Python 3.10, CUDA 12.6 and an Ampere or newer NVIDIA GPU. Training was checked on A800 80 GB GPUs. The supplied configuration uses eight GPUs; memory use depends on session length and batch size.

Building FlashAttention from source also requires the CUDA toolkit (`nvcc`) and a C++ compiler. The Python environment uses PyTorch 2.7.0, Transformers 4.57.0, Diffusers 0.37.0 and FlashAttention 2.7.4.post1.

```bash
git clone https://github.com/yediong/Movens-Live.git
cd Movens-Live
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip 'setuptools>=77' wheel packaging ninja psutil
python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e '.[render]'
MAX_JOBS=4 python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
hf download Qwen/Qwen2.5-Omni-3B --local-dir checkpoints/Qwen2.5-Omni-3B
hf download Tinghong-Ye66/Movens-Live --local-dir checkpoints/Movens-Live
```

The Movens-Live download is needed for inference and evaluation. Training initializes from Qwen2.5-Omni-3B and creates new task-specific weights. Dataset and Movens-Duplex benchmark assets will be released separately.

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

python evaluate.py validation --checkpoint checkpoints/Movens-Live \
  --data data/prepared --backbone checkpoints/Qwen2.5-Omni-3B

python evaluate.py trajectory --prediction outputs/demo/motion.npy --reference reference.npy
```

Training starts at step 0 with a new optimizer. Saves occur at completed session boundaries under `runs/`; the run directory contains its configuration and checkpoints. The prepared-session format is specified in [`docs/data.md`](docs/data.md).

Validation reports native losses and interaction decisions. Trajectory evaluation reports physical joint, root, velocity and acceleration errors on equal-length, aligned sequences. These diagnostics are separate from the paper's Movens-Duplex tables.

## Render

Use the 29-DoF G1 assets from [Unitree MuJoCo](https://github.com/unitreerobotics/unitree_mujoco). Headless rendering requires EGL/OpenGL libraries; on Ubuntu install them with `sudo apt-get install libegl1 libopengl0`. The render extra supplies MuJoCo and FFmpeg.

```bash
git clone https://github.com/unitreerobotics/unitree_mujoco.git assets/unitree_mujoco
MUJOCO_GL=egl python render.py --motion outputs/demo/motion.npy \
  --scene assets/unitree_mujoco/unitree_robots/g1/scene_29dof.xml \
  --audio outputs/demo/speech.wav --output outputs/demo.mp4
```

Rendering is kinematic playback. A physical robot requires its own tracking controller.

## License

Code: [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for Psi0 and Qwen2.5-Omni attribution. The Qwen2.5-Omni-3B backbone and derived weights are subject to the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/main/LICENSE); robot assets retain their upstream license.
