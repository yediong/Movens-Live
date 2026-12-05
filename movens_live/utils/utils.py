from __future__ import annotations
import os
import random
import re
import importlib.util
import sys
from typing import Union
from pathlib import Path
from typing import Callable, Optional
import importlib.resources as resources
import zipfile
import numpy as np
import torch
from PIL import Image
from copy import deepcopy
import tyro
import sys


def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def flatten(dictionary, parent_key="", separator="/"):
    from collections.abc import MutableMapping

    items = []
    for key, value in dictionary.items():
        new_key = parent_key + separator + key if parent_key else key
        if isinstance(value, MutableMapping):
            items.extend(flatten(value, new_key, separator=separator).items())
        else:
            if callable(getattr(value, "item", None)):
                value = value.item()
            items.append((new_key, value))
    return dict(items)


def nice(x):
    if type(x) == float:
        return f"{x:.1e}"
    elif type(x) == list or type(x) == tuple:
        return ",".join([f"{i:.1e}" for i in x])
    return x


def shorten(x):
    if "_" in x or "-" in x:
        return "".join([y[0] for y in re.split("[-_]", x)])
    return f"{x[:6]}"


def inspect(x):
    return (x.max(), x.min(), x.mean(), x.std())


def pt_to_pil(x, normalized=True):
    s, b = (0.5, 0.5) if normalized else (1.0, 0.0)
    return Image.fromarray(
        ((x.float() * s + b).clamp(0, 1) * 255.0).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    )


def rmse(l1_err_list):
    squared_errors = l1_err_list**2
    mean_squared_error = np.mean(squared_errors)
    rmse_value = np.sqrt(mean_squared_error)
    return rmse_value


def snake_to_pascal(snake_str: str) -> str:
    parts = re.split("[-_]", snake_str)
    return "".join([parts[0].capitalize()] + [p.capitalize() for p in parts[1:]])


def set_global_seed(seed: int, get_worker_init_fn: bool = False) -> Optional[Callable[[int], None]]:
    import numpy as np
    import torch

    assert np.iinfo(np.uint32).min < seed < np.iinfo(np.uint32).max, (
        "Seed outside the np.uint32 bounds!"
    )
    os.environ["EXPERIMENT_GLOBAL_SEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return worker_init_function if get_worker_init_fn else None


def worker_init_function(worker_id: int) -> None:
    import numpy as np
    import torch

    global_rank, process_seed = (int(os.environ["LOCAL_RANK"]), torch.initial_seed())
    base_seed = process_seed - worker_id
    seed_seq = np.random.SeedSequence([base_seed, worker_id, global_rank])
    np.random.seed(seed_seq.generate_state(4))
    torch_seed_seq, random_seed_seq = seed_seq.spawn(2)
    torch.manual_seed(torch_seed_seq.generate_state(1, dtype=np.uint64)[0])
    random_seed = (
        random_seed_seq.generate_state(2, dtype=np.uint64).astype(list) * [1 << 64, 1]
    ).sum()
    random.seed(random_seed)


def get_asset_dir() -> Path:
    return (resources.files(__package__.split(".")[0]) / ".." / "..").resolve() / "assets"


def get_cache_dir() -> Path:
    if "HF_HOME" in os.environ:
        return Path(os.environ["HF_HOME"])
    return (resources.files(__package__.split(".")[0]) / ".." / "..").resolve() / ".cache"


def get_data_dir():
    if "DATA_HOME" in os.environ:
        return Path(os.environ["DATA_HOME"])
    if "MOVENS_HOME" in os.environ:
        return Path(os.environ["MOVENS_HOME"]) / "data"
    return (resources.files(__package__.split(".")[0]) / ".." / "..").resolve() / ".data"


def get_we_dir():
    return (resources.files(__package__.split(".")[0]) / ".." / "..").resolve()


def resolve_data_path(path: Union[str, Path], auto_download=False) -> Path:
    return resolve_path(path, subdir="data", auto_download=auto_download)


def resolve_path(path: Union[str, Path], subdir="data", auto_download=False) -> Path:
    if Path(path).absolute().exists():
        return Path(path).absolute()
    source_dir = get_asset_dir() / path
    if source_dir.exists():
        return source_dir
    if "DATA_HOME" in os.environ and subdir == "data":
        data_dir = Path(os.environ["DATA_HOME"])
        filepath = data_dir / path
        if filepath.exists():
            return filepath
    if "MOVENS_HOME" in os.environ:
        proj_dir = Path(os.environ["MOVENS_HOME"])
        filepath = proj_dir / subdir / path
        if filepath.exists():
            return filepath
    if auto_download:
        from huggingface_hub import snapshot_download

        repo_id = "USC-MOVENS-Lab/movens_live-data"
        filename = path if isinstance(path, str) else path.name
        try:

            def _parse_zip_file_from_rel_path(rel_path: str) -> str:
                pattern = "^assets/robots/([^/]+)/.+\\.urdf$"
                match = re.match(pattern, rel_path)
                if match:
                    robot_name = match.group(1)
                    return f"assets/robots/{robot_name}.zip"

            zip_file = _parse_zip_file_from_rel_path(filename)
            snapshot_download(
                repo_id="USC-MOVENS-Lab/movens_live-data",
                allow_patterns=[zip_file],
                local_dir=os.getcwd(),
                repo_type="dataset",
            )
            with zipfile.ZipFile(zip_file, "r") as zip_ref:
                zip_ref.extractall(os.path.dirname(zip_file))
        except Exception as e:
            print(f"Failed to download {filename} from HuggingFace repo {repo_id}: {e}")
            raise e
    return Path(path)


def move_to_device(batch, device, dtype=None):
    if isinstance(batch, torch.Tensor):
        if dtype is not None:
            return batch.to(device, dtype)
        else:
            return batch.to(device)
    elif isinstance(batch, dict):
        return {key: move_to_device(value, device, dtype) for key, value in batch.items()}
    elif isinstance(batch, list):
        return [move_to_device(item, device, dtype) for item in batch]
    elif isinstance(batch, tuple):
        return tuple((move_to_device(item, device, dtype) for item in batch))
    elif isinstance(batch, np.ndarray):
        tensor = torch.from_numpy(batch)
        if dtype is not None:
            return tensor.to(device, dtype)
        else:
            return tensor.to(device)
    else:
        try:
            import transformers

            if isinstance(batch, transformers.feature_extraction_utils.BatchFeature):
                return batch.to(device)
        except ImportError:
            pass
        return batch


def overlay(rgb, traj2d, black=0.0, eps=0.0):
    import torch

    rgb = torch.clone(rgb)
    lower = black + eps
    rgb[traj2d > lower] = traj2d[traj2d > lower]
    return rgb


def count_parameters(model, trainable: bool = False):
    total_params = sum((p.numel() for p in model.parameters()))
    if trainable:
        trainable_params = sum((p.numel() for p in model.parameters() if p.requires_grad))
        return (total_params, trainable_params)
    else:
        return total_params


def str_to_tensor(s: str):
    return torch.tensor(list(s.encode("utf-8")), dtype=torch.uint8)


def tensor_to_str(t):
    return bytes(t.tolist()).decode("utf-8")


def string_compatible_collate(batch):
    collated = {}
    keys = batch[0].keys()
    for k in keys:
        values = [d[k] for d in batch]
        if isinstance(values[0], str):
            tensors = [str_to_tensor(v) for v in values]
            padded = torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True)
            collated[f"{k}_str"] = padded
        elif torch.is_tensor(values[0]):
            collated[k] = torch.stack(values)
        elif isinstance(values[0], np.ndarray):
            collated[k] = torch.from_numpy(np.stack(values))
        elif isinstance(values[0], dict):
            collated[k] = string_compatible_collate(values)
        else:
            collated[k] = torch.tensor(np.array(values))
    return collated


from typing import TypeVar

T = TypeVar("T")


def batch_str_to_tensor(batch: T) -> T:
    import torch

    if isinstance(batch, torch.Tensor):
        return batch_str_to_tensor({"data": batch})["data"]
    ret = {}
    for k, v in batch.items():
        if k.endswith("_str"):
            v = [tensor_to_str(s) for s in v]
        ret[k.replace("_str", "")] = v
    return ret


def extract_args_from_shell_script(script_path):
    with open(script_path, "r") as f:
        content = f.read()
    args_match = re.search('args="([^"]+)"', content, re.DOTALL)
    if args_match:
        args_content = args_match.group(1)
        args_list = [
            arg.strip().rstrip("\\").strip()
            for arg in args_content.split("\n")
            if arg.strip() and (not arg.strip().startswith("#"))
        ]
        final_args = []
        for arg in args_list:
            if arg:
                final_args.extend(arg.split())
        return final_args
    print("Could not find args variable in the script.")
    return []


def parse_args_to_tyro_config(args_or_script_path: Path | str, force_rewrite_config_file=False):
    assert Path(args_or_script_path).exists(), f"Path does not exist: {args_or_script_path}"
    if str(args_or_script_path).endswith(".sh"):
        print(f"Parsing configuration {args_or_script_path}")
        argv = [sys.argv[0]] + extract_args_from_shell_script(args_or_script_path)
    else:
        argv = []
        with open(args_or_script_path, "r") as f:
            for line in f:
                argv.extend(line.strip().split())
    assert len(argv) > 1, "Please put all arguments in a spererate variable, eg., args=..."
    sys.argv = argv
    try:
        module = importlib.import_module(f"movens_live.config.train.{sys.argv[1]}")
        DynamicLaunchConfigClass = getattr(module, "DynamicLaunchConfig")
        config = tyro.cli(
            DynamicLaunchConfigClass,
            config=(tyro.conf.ConsolidateSubcommandArgs,),
            args=sys.argv[2:],
        )
    except Exception as e:
        print(f"Failed to import config module 'movens_live.config.train.{sys.argv[1]}'")
        raise e
    return config


def batchify(data):
    data = deepcopy(data)
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            data[k] = v[None]
        elif isinstance(v, np.ndarray):
            data[k] = torch.from_numpy(v)[None]
        elif isinstance(v, str):
            data[k] = [v]
    return data


def make_image_grid(images, nrows=None, ncols=None):
    num_images = len(images)
    if nrows is None and ncols is None:
        if num_images <= 3:
            nrows, ncols = (1, num_images)
        else:
            grid_size = int(np.ceil(np.sqrt(num_images)))
            nrows, ncols = (grid_size, grid_size)
            if (nrows - 1) * ncols >= num_images:
                nrows -= 1
    elif nrows is None:
        nrows = int(np.ceil(num_images / (ncols or 1)))
    else:
        ncols = int(np.ceil(num_images / nrows))
    H, W = images[0].size
    grid = Image.new("RGB", size=(ncols * W, nrows * H))
    for i, image in enumerate(images):
        row, col = divmod(i, ncols or 1)
        grid.paste(image, box=(col * W, row * H))
    return grid


def pad_to_len(x, target_len, dim=1, pad_value=0.0):
    current_len = x.shape[dim]
    if current_len >= target_len:
        mask = np.ones(x.shape, dtype=bool)
        return (x, mask)
    pad_width = [(0, 0)] * x.ndim
    pad_width[dim] = (0, target_len - current_len)
    padded = np.pad(x, pad_width, mode="constant", constant_values=pad_value)
    mask_shape = list(x.shape)
    mask_shape[dim] = target_len
    mask = np.ones(mask_shape, dtype=bool)
    idx = [slice(None)] * x.ndim
    idx[dim] = slice(current_len, target_len)
    mask[tuple(idx)] = False
    return (padded, mask)
