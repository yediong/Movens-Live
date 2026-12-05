import json
from pathlib import Path
from .recipe import DynamicLaunchConfig


def load_config(path):
    return DynamicLaunchConfig.model_validate(json.loads(Path(path).read_text()))
