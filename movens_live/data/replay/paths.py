from pathlib import Path


def asset_path(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid asset path: {path}")
    return root / path
