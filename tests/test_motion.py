from types import SimpleNamespace

import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from movens_live.config.io import load_config
from movens_live.models.motion_branch import MotionBranch
from movens_live.runtime.motion_rollout import _flow_action
from movens_live.training.full_duplex import FullDuplexTrainer


def test_small_motion_branch_backward_and_sampling():
    torch.manual_seed(42)
    cfg = load_config("configs/train.json").model
    cfg.hidden_dim = 64
    cfg.nhead = 4
    cfg.num_blocks = 1
    cfg.streaming_qwen_enabled = False
    cfg.control_head_type = "mlp"
    cfg.predict_motion_duration = False
    cfg.streaming_memory_dim = 64
    cfg.instruction_recency_slots = 0
    cfg.instruction_memory_mode = "legacy"
    model = MotionBranch(cfg, vlm_model=None)
    model.noise_scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)
    optimizer = torch.optim.AdamW(model.action_header.parameters(), lr=1e-4)
    condition = SimpleNamespace(
        vlm_hidden_states=torch.randn(1, 4, cfg.view_feature_dim),
        attention_mask=torch.ones(1, 4, dtype=torch.long),
    )
    inputs = dict(
        condition=condition,
        states=torch.randn(1, 1, cfg.odim),
        future_progress=torch.randn(1, 30, 5),
    )
    clean = torch.randn(1, 30, 40)
    noise = torch.randn_like(clean)
    noisy = (clean + noise) * 0.5
    velocity = model.forward_action_conditioned(
        **inputs,
        action_samples=noisy,
        known_action_prefix=None,
        timestep=torch.full((1, 30), 500.0),
    )
    error = (velocity - (noise - clean)).square()
    mask = torch.ones_like(error)
    mask[:, :10] = 0
    loss = FullDuplexTrainer._masked_action_loss_per_sample_by_dim(
        error, mask, reference_frames=20
    ).mean()
    torch.testing.assert_close(loss, error[:, 10:].sum(1).mean())
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(
        model.action_header.parameters(), 1.0, error_if_nonfinite=True
    )
    assert grad > 0
    optimizer.step()
    model.eval()
    with torch.no_grad():
        chunk = _flow_action(
            model,
            **inputs,
            known_prefix=clean[:, :10],
            num_inference_steps=3,
            generator=torch.Generator().manual_seed(42),
        )
    assert chunk.shape == clean.shape
    assert torch.isfinite(chunk).all()
    torch.testing.assert_close(chunk[:, :10], clean[:, :10])


def test_flow_inversion():
    clean = torch.randn(3, 30, 40)
    velocity = torch.randn_like(clean) - clean
    sigma = torch.tensor([0.0, 0.4, 1.0])
    mixed = clean + sigma[:, None, None] * velocity
    recovered = FullDuplexTrainer._flow_velocity_to_clean_action(mixed, velocity, sigma)
    torch.testing.assert_close(clean, recovered)
