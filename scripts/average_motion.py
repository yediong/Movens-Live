import argparse
from pathlib import Path
import shutil
from safetensors.torch import load_file, save_file


def main():
    parser = argparse.ArgumentParser(
        description="Interpolate the action head; retain all other parent tensors."
    )
    parser.add_argument("--parent", required=True)
    parser.add_argument("--trained", required=True)
    parser.add_argument("--fraction", type=float, default=0.75)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    parent, trained, output = map(Path, (args.parent, args.trained, args.output))
    if not 0 <= args.fraction <= 1:
        raise ValueError("fraction must lie in [0, 1]")
    state = load_file(str(parent / "model.safetensors"))
    candidate = load_file(str(trained / "model.safetensors"))
    for name in state:
        if name.startswith("action_header."):
            state[name] = (
                (1 - args.fraction) * state[name].float() + args.fraction * candidate[name].float()
            ).to(state[name].dtype)
    output.mkdir(parents=True, exist_ok=True)
    save_file(state, str(output / "model.safetensors"))
    for name in ("config.json", "initial_state.npy"):
        shutil.copyfile(parent / name, output / name)


if __name__ == "__main__":
    main()
