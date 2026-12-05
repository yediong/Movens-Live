import argparse
from movens_live.config.io import load_config


def main():
    parser = argparse.ArgumentParser(description="Train Movens-Live.")
    parser.add_argument("--config", default="configs/train.json")
    parser.add_argument("--data")
    parser.add_argument("--backbone")
    parser.add_argument("--resume")
    parser.add_argument("--init", help="Initialize weights with a fresh optimizer")
    parser.add_argument("--output")
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.data:
        config.data.prepared_root = args.data
    if args.backbone:
        config.model.model_name_or_path = args.backbone
    if args.output:
        config.train.output_dir = args.output
    if args.steps:
        config.train.max_training_steps = args.steps
    if args.init:
        config.train.initial_checkpoint = args.init
    if args.resume:
        config.train.resume_from_checkpoint = args.resume
        config.train.resume_load_full_state = True
    from movens_live.training.loop import train

    train(config)


if __name__ == "__main__":
    main()
