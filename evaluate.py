import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Evaluate Movens-Live.")
    sub = parser.add_subparsers(dest="mode", required=True)
    val = sub.add_parser(
        "validation", help="Native teacher-forced losses and interaction decisions"
    )
    val.add_argument("--checkpoint", required=True)
    val.add_argument("--data", required=True)
    val.add_argument("--backbone")
    val.add_argument("--output", default="outputs/validation")
    val.add_argument(
        "--batches", type=int, default=-1, help="-1 evaluates the complete validation split"
    )
    trajectory = sub.add_parser("trajectory", help="Aligned physical trajectory errors")
    trajectory.add_argument("--prediction", required=True)
    trajectory.add_argument("--reference", required=True)
    trajectory.add_argument("--fps", type=float, default=50)
    trajectory.add_argument("--output", default="outputs/trajectory.json")
    args = parser.parse_args()
    if args.mode == "validation":
        from movens_live.config.io import load_config
        from movens_live.training.loop import train

        config = load_config(Path(args.checkpoint) / "config.json")
        config.eval = True
        config.data.prepared_root = args.data
        config.train.initial_checkpoint = args.checkpoint
        config.train.resume_from_checkpoint = None
        config.train.output_dir = args.output
        config.train.val_num_batches = args.batches
        config.train.train_batch_size = 1
        config.train.val_batch_size = 1
        if args.backbone:
            config.model.model_name_or_path = args.backbone
        train(config)
    else:
        import numpy as np
        from movens_live.runtime.rollout import body_metrics

        metrics = body_metrics(np.load(args.prediction), np.load(args.reference), fps=args.fps)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
