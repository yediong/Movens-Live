import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Export a training checkpoint for inference.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", required=True, help="Checkpoint directory")
    parser.add_argument("--initial-state", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((Path(args.run) / "run_config.json").read_text())
    config["train"].update(resume_from_checkpoint=None, initial_checkpoint=None, output_dir="runs")
    config["data"]["prepared_root"] = "data/prepared"
    config["model"]["model_name_or_path"] = "Qwen/Qwen2.5-Omni-3B"
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    shutil.copyfile(Path(args.checkpoint) / "model.safetensors", output / "model.safetensors")
    shutil.copyfile(args.initial_state, output / "initial_state.npy")


if __name__ == "__main__":
    main()
