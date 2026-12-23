from pathlib import Path

import json
import time
import os
import platform
import gc


def main_video_content(request, video_input):
    if not request.get("prompt_before_video", False):
        return [video_input, dict(type="text", text=request["prompt"])]
    text = request["prompt"]
    before, sep, after = text.rpartition("\nTARGET ACTION:")
    if sep:
        return [
            dict(type="text", text=before + "\n"),
            video_input,
            dict(type="text", text="TARGET ACTION:" + after),
        ]
    return [dict(type="text", text=text), video_input]


def run(args):

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["FORCE_QWENVL_VIDEO_READER"] = "torchvision"
    import torch
    import transformers
    import importlib.metadata
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from qwen_vl_utils import process_vision_info

    b = Path(__file__).resolve().parents[2]
    out = b / args.output
    sources = (
        json.loads((out / "model-sources.json").read_text())
        if (out / "model-sources.json").exists()
        else {}
    )
    source = sources.get(args.model, {})
    modeldir = Path(source.get("path", str(b / "vendor/models" / args.model)))
    if not (modeldir / "config.json").exists():
        raise FileNotFoundError(f"Mirror download not complete: {modeldir}")
    requests = [
        json.loads(l) for l in (out / "requests.jsonl").read_text().splitlines() if l.strip()
    ]
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid query shard")
    requests = requests[args.shard_index :: args.num_shards]
    if args.limit:
        requests = requests[: args.limit]
    folder = out / "results" / args.model
    folder.mkdir(exist_ok=True, parents=True)
    cuda = args.device.startswith("cuda")
    if cuda:
        gate = out / "gpu-access.json"
        if not gate.exists():
            gate = b / "artifacts/motion_detection/vlm_motion/gpu-access.json"
        if gate.exists() and not json.loads(gate.read_text()).get("allowed", False):
            raise RuntimeError("GPU allocation has not been released by the user; use --device cpu")
        torch.cuda.set_device(args.device)
        memory_limit = float(os.environ.get("HFD_VLM_GPU_LIMIT_GIB", "0"))
        if memory_limit > 0:
            torch.cuda.set_per_process_memory_fraction(
                min(
                    1.0,
                    memory_limit
                    * 1024**3
                    / torch.cuda.get_device_properties(torch.device(args.device)).total_memory,
                ),
                torch.device(args.device),
            )
    torch.manual_seed(args.seed)
    quota = Path("/sys/fs/cgroup/cpu.max")
    allowed = 16
    if quota.exists():
        parts = quota.read_text().split()
        if parts[0] != "max":
            allowed = max(1, int(parts[0]) // int(parts[1]))
    torch.set_num_threads(4 if cuda else min(16, allowed))
    processor = AutoProcessor.from_pretrained(modeldir, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        modeldir,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": args.device},
        attn_implementation="sdpa",
    )
    model.eval()
    plan = json.loads(
        (
            out / ("model-plan-0.json" if args.model == "Qwen3.5-4B" else "model-plan-1.json")
        ).read_text()
    )
    meta = dict(
        model=plan["repo"],
        revision=source.get("revision", plan["revision"]),
        requested_official_revision=plan["revision"],
        model_path=str(modeldir),
        weight_source=source.get("source", "HF_mirror_pinned_download"),
        transformers=transformers.__version__,
        torch=torch.__version__,
        qwen_vl_utils=importlib.metadata.version("qwen-vl-utils"),
        python=platform.python_version(),
        GPU_limit_GiB=float(os.environ.get("HFD_VLM_GPU_LIMIT_GIB", "0")) or None,
        device=torch.cuda.get_device_name() if cuda else "CPU",
        torch_threads=torch.get_num_threads(),
        visible_physical_GPUs=os.environ.get("CUDA_VISIBLE_DEVICES"),
        dtype="bfloat16",
        attention="sdpa",
        seed=args.seed,
        do_sample=False,
        max_new_tokens=args.max_new_tokens,
        enable_thinking=False,
        actual_input="native video with video_metadata timestamps; no GT boundaries",
        GPU_total_GiB=torch.cuda.get_device_properties(torch.device(args.device)).total_memory
        / 1024**3
        if cuda
        else None,
    )
    version_path = out / "code-version.json"
    if version_path.exists():
        meta["code_version"] = json.loads(version_path.read_text())
    meta.update(shard_index=args.shard_index, num_shards=args.num_shards, process_id=os.getpid())
    (folder / f"runtime-shard{args.shard_index}.json").write_text(json.dumps(meta, indent=2))
    (folder / "runtime.json").write_text(json.dumps(meta, indent=2))
    for i, request in enumerate(requests):
        path = folder / (request["query_id"] + ".json")
        if path.exists():
            previous = json.loads(path.read_text())
            if previous.get("request") != request:
                raise ValueError(
                    "Existing output has a different request. Choose a new --output directory."
                )
            if previous.get("status") == "ok":
                continue
        start = time.time()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        try:
            video_input = dict(
                type="video",
                video=Path(request["video"]).resolve().as_uri(),
                max_pixels=request["max_pixels"],
                min_pixels=32 * 32,
            )
            if request.get("sampling_nframes"):
                video_input["nframes"] = request["sampling_nframes"]
            else:
                video_input.update(
                    fps=request["sampled_video_fps"], max_frames=request["max_frames"]
                )
            content = []
            expected_frames = []
            if request.get("reference_video"):
                content.append(
                    dict(
                        type="text",
                        text="Video 1: independent action example, not the session to annotate.",
                    )
                )
                content.append(
                    dict(
                        type="video",
                        video=Path(request["reference_video"]).resolve().as_uri(),
                        nframes=request["reference_nframes"],
                        max_pixels=request["max_pixels"],
                        min_pixels=32 * 32,
                    )
                )
                expected_frames.append(request["reference_nframes"])
                content.append(
                    dict(
                        type="text",
                        text="Video 2: target session. Return timestamps ONLY from this video's clock.",
                    )
                )
            content.extend(main_video_content(request, video_input))
            expected_frames.append(request.get("sampling_nframes"))
            messages = [dict(role="user", content=content)]
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            images, videos, kwargs = process_vision_info(
                messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True
            )
            if videos is None:
                raise ValueError("No native video was decoded")
            frames, metadata = zip(*videos)
            actual_frames = [int(x.shape[0]) for x in frames]
            requested_frames = request.get("sampling_nframes")
            if any(
                requested and actual < requested
                for actual, requested in zip(actual_frames, expected_frames)
            ):
                raise ValueError(
                    "Decoded frame count fell below the requested minimum; refusing silent downsampling"
                )
            inputs = processor(
                text=text,
                images=images,
                videos=list(frames),
                video_metadata=list(metadata),
                do_resize=False,
                return_tensors="pt",
                **kwargs,
            ).to(model.device)
            if "pixel_values_videos" not in inputs or inputs["pixel_values_videos"].numel() == 0:
                raise ValueError("No actual video pixels reached the model")
            video_grid = (
                inputs["video_grid_thw"].detach().cpu().tolist()
                if "video_grid_thw" in inputs
                else None
            )
            input_tokens = int(inputs.input_ids.shape[-1])
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.0,
                )
            response = processor.batch_decode(
                [generated[0][input_tokens:]],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]

            def serial(value):
                if isinstance(value, dict):
                    return {str(k): serial(v) for k, v in value.items()}
                if isinstance(value, (list, tuple)):
                    return [serial(v) for v in value]
                if hasattr(value, "tolist"):
                    return value.tolist()
                if hasattr(value, "__dict__"):
                    return serial(vars(value))
                if isinstance(value, (str, int, float, bool, type(None))):
                    return value
                return str(value)

            record = dict(
                query_id=request["query_id"],
                status="ok",
                response=response,
                elapsed_seconds=time.time() - start,
                input_tokens=input_tokens,
                generated_tokens=int(generated.shape[-1] - input_tokens),
                video_metadata=serial(metadata),
                sampling_kwargs=serial(kwargs),
                video_grid_thw=video_grid,
                actual_sampled_frames=actual_frames,
                device="GPU" if cuda else "CPU",
                peak_allocated_GiB=torch.cuda.max_memory_allocated() / 1024**3 if cuda else None,
                peak_reserved_GiB=torch.cuda.max_memory_reserved() / 1024**3 if cuda else None,
            )
        except Exception as exc:
            record = dict(
                query_id=request["query_id"],
                status="error",
                reason=type(exc).__name__ + ": " + str(exc),
                elapsed_seconds=time.time() - start,
            )
        record["request"] = request
        record["model_revision"] = source.get("revision", plan["revision"])
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        temporary.replace(path)
        print(
            "VLM_QUERY",
            args.model,
            i + 1,
            len(requests),
            record["status"],
            request["query_id"],
            flush=True,
        )
        if record["status"] == "error":
            print(record["reason"], flush=True)

        inputs = generated = images = videos = frames = metadata = None
        gc.collect()
    print("VLM_RAW_INPUTS_COMPLETE", flush=True)
