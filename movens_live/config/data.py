from __future__ import annotations
from movens_live.config.config import DataConfig


class SessionDataConfig(DataConfig):
    motion_only: bool = False
    prepared_root: str = ""
    speech_visual_qa_enabled: bool = False
    task_name: str = "audio_command_text"
    action_exec_horizon: int = 20
    motion_fps: int = 50
    control_post_idle_sampling: str = "legacy_uniform"

    def __call__(self, split="train", transform_kwargs=None, **kwargs):
        from movens_live.data.prepared import PreparedSessions

        return PreparedSessions(self.prepared_root, split, motion_only=self.motion_only)
