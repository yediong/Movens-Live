import argparse
from pathlib import Path

from movens_live.artifacts import check_export


def check_data(root, limit):
    from movens_live.data.prepared import PreparedSessions

    train, val = (PreparedSessions(root, split) for split in ("train", "val"))
    for key in ("id", "path"):
        seen = {row[key] for row in train.rows}
        if any(row[key] in seen for row in val.rows):
            raise ValueError(f"Training and validation splits share a session {key}")
    for split, sessions in (("train", train), ("val", val)):
        count = min(limit, len(sessions)) if limit else len(sessions)
        for index in range(count):
            source = sessions[index]
            steps = source["steps"]
            labels = ("idle", "listen", "motion")
            phases = [s["phase"] for s in steps]
            if set(phases) - set(labels) or not {"listen", "motion"} <= set(phases):
                raise ValueError(f"Expected listen and motion frames for {source['source_id']}")
            if any(phases.count(key) != int(source[f"action_{key}_steps"]) for key in labels):
                raise ValueError(f"Invalid frame counts for {source['source_id']}")
            packets = source["speech_packets"]
            if not packets or len(packets) != sum(bool(s["update_semantic_cache"]) for s in steps):
                raise ValueError(f"Invalid packet count for {source['source_id']}")
            for packet in packets:
                if packet["reply_label"] not in (0, 1) or not isinstance(
                    packet["answer_target"], str
                ):
                    raise ValueError(f"Invalid reply target for {source['source_id']}")
            window = -1
            for i, step in enumerate(steps):
                update = bool(step["update_semantic_cache"])
                if update:
                    window += 1
                    if (
                        not {
                            "stream_input_ids",
                            "stream_attention_mask",
                            "stream_input_features",
                            "stream_feature_attention_mask",
                        }
                        <= step.keys()
                    ):
                        raise ValueError(f"Missing streaming features at step {i}")
                if (
                    str(step["source_id"]) != str(source["source_id"])
                    or step["semantic_window_index"] != window
                ):
                    raise ValueError(f"Session or packet mismatch at step {i}")
                if update != (step["action_substep"] == 0):
                    raise ValueError(f"Invalid action substep at step {i}")
                if (
                    not {
                        "progress",
                        "semantic_frame_id",
                        "control_label",
                        "motion_duration_target_seconds",
                        "motion_duration_target_mask",
                    }
                    <= step.keys()
                ):
                    raise ValueError(f"Missing training targets at step {i}")
                if step["step_index"] != i or not 0 <= step["semantic_window_index"] < len(packets):
                    raise ValueError(f"Invalid timeline for {source['source_id']} at step {i}")
                for field, shape in {
                    "actions": (30, 40),
                    "states": (1, 40),
                    "actions_mask": (30, 40),
                    "raw_actions": (30, 40),
                    "smoothness_context_actions": (2, 40),
                    "future_progress": (30, 5),
                    "action_control_labels": (30,),
                }.items():
                    if tuple(step[field].shape) != shape:
                        raise ValueError(f"{source['source_id']} step {i} requires {field}{shape}")
        print(f"{split}: checked {count}/{len(sessions)} sessions")


def check_gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use an Ampere or newer NVIDIA GPU.")
    if torch.cuda.get_device_capability()[0] < 8 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A GPU with native bfloat16 support is required")
    from flash_attn import flash_attn_func

    q = torch.randn((1, 8, 1, 64), device="cuda", dtype=torch.bfloat16)
    if not torch.isfinite(flash_attn_func(q, q, q, causal=True)).all():
        raise RuntimeError("FlashAttention returned non-finite values")
    print(f"CUDA and FlashAttention: {torch.cuda.get_device_name()}")


def main():
    parser = argparse.ArgumentParser(
        description="Check the release configuration and local assets."
    )
    parser.add_argument("--config", default="configs/train.json")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data", type=Path, help="Prepared sessions from a trusted source")
    parser.add_argument("--limit", type=int, default=1, help="Sessions per split, 0 for all")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    from movens_live.config.io import load_config

    config = load_config(args.config)
    print(
        f"Config: {config.exp}, {config.model.action_representation}, {config.data.motion_fps} Hz"
    )
    if args.checkpoint:
        print(f"Verified SHA-256 and {check_export(args.checkpoint)} tensor entries")
    if args.data:
        check_data(args.data, args.limit)
    if args.gpu:
        check_gpu()


if __name__ == "__main__":
    main()
