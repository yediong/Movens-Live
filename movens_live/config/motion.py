from typing import Optional, List
from movens_live.config.config import ModelConfig
from pydantic import Field
from movens_live.artifacts import BACKBONE


class MotionGeneratorConfig(ModelConfig):
    resnet_store_path: str | None = None
    pretrained_action_header_path: str | None = None
    rtc: bool = False
    max_delay: int = 8
    action_dim: int = 7
    action_chunk_size: int = 6
    action_exec_horizon: int = 6
    observation_horizon: int = 1
    img_chunk: int = 1
    n_cams: int = 1
    use_obs: str = "add_token"
    use_future_progress_embedding: bool = False
    future_progress_dim: int = 5
    dropout: float = 0.1
    noise_scheduler: str = "flow"
    train_diffusion_steps: int = 1000
    eval_diffusion_steps: int = 10
    share_cam_features: bool = False
    early_fusion: bool = False
    odim: int = 15
    n_conditions: Optional[int] = 1
    token_fusion: Optional[str] = "concat"
    loss_w: List[float] = Field(default_factory=lambda: [0.1, 0.2, 0.1])
    time_dim: int = 256
    hidden_dim: int = 1536
    num_blocks: int = 6
    dim_feedforward: int = 2048
    nhead: int = 24
    qk_norm: Optional[str] = "fp32_layer_norm"
    activation: str = "gelu"
    view_feature_dim: int = 1920
    use_film: bool = False
    combined_temb: bool = False
    use_dit: bool = False
    weight_decay: float = 0.01
    model_name_or_path: str = BACKBONE
    vlm_ckpt_step: str | None = None
    tune_vlm: bool = False
    tune_mm_llm: bool = False
    tune_mm_vision: bool = False
    tune_mm_mlp: bool = False
    gradient_checkpointing: bool = True
    lang_backbone_lr: float = 1e-05
    mm_projector_lr: float = 1e-05
    vision_tower_lr: float = 1e-06
    optim: str = "adamw_torch"
    model_max_length: int = 4096
    data_flatten: bool = True
    data_packing: bool = True
    max_pixels: int = 576 * 28 * 28
    min_pixels: int = 16 * 28 * 28
