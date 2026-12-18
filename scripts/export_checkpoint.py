import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from safetensors.torch import load_file, save_file

from movens_live.artifacts import BACKBONE, check_pose, sha256
from movens_live.config.io import load_config


def public_config(run):
    config = load_config(Path(run) / "run_config.json").model_dump(mode="json")
    config.update(exp="movens_live", timestamp=None, evaluation_checkpoint=None, eval=False)
    config["log"].update(logging_dir="logs", report_to=None)
    config["wandb"] = {"project": "movens-live"}
    config["train"].update(output_dir="runs", deepspeed_config="")
    config["data"]["prepared_root"] = "data/prepared"
    config["data"]["transform"]["field"]["stat_path"] = ""
    config["data"]["transform"]["repack"]["dataset_name"] = "movens-g1"
    config["model"].update(
        model_name_or_path=BACKBONE, resnet_store_path=None, pretrained_action_header_path=None
    )
    return config


def export(run, checkpoint, initial_state, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new export directory: {output}")
    config = public_config(run)
    initial = check_pose(np.load(initial_state, allow_pickle=False))
    state = load_file(str(Path(checkpoint) / "model.safetensors"), device="cpu")
    if not state:
        raise ValueError("Empty model checkpoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        staging = Path(folder) / "export"
        staging.mkdir()
        weights = staging / "model.safetensors"
        save_file(
            state, str(weights), metadata={"format": "movens_live_v1", "base_model": BACKBONE}
        )
        np.save(staging / "initial_state.npy", initial)
        manifest = dict(
            format="movens_live_v1",
            base_model=BACKBONE,
            weight_bytes=weights.stat().st_size,
            weight_sha256=sha256(weights),
            tensor_count=len(state),
            inference_only=True,
            original_paper_checkpoint=False,
        )
        for name, data in [("config", config), ("checkpoint", manifest)]:
            (staging / f"{name}.json").write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n"
            )
        staging.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description="Export a training checkpoint for inference.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--initial-state", required=True)
    parser.add_argument("--output", required=True)
    print(export(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
