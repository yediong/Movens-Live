"""Run the motion quality evaluator with the pinned companion library."""

from pathlib import Path
import importlib.util
import json
import os
import subprocess
import sys
import time
import numpy as np
from ..io import sha256, write_json

COLUMNS = (
    "FID",
    "Matching",
    "R@1",
    "R@2",
    "R@3",
    "Diversity",
    "C-Slide",
    "Jerk",
    "MPJPE",
    "g-MPJPE",
    "E_vel",
    "E_acc",
    "Fall",
    "J-Limit",
)
ARCHIVE_SHA = "0d5a631a11c5a499f40f578f641671a3006564d030ef6b22d3a391973f6d2137"
OMG_ARCHIVE_SHA = "a62c23b723a5778f13ded2b4b4eccce39257d4362c5ad2f7e4da7ec5cb9369e0"


class OmniHM:
    def __init__(self, config, bench_root=None):
        self.bench_root = Path(bench_root or Path(__file__).resolve().parents[2])
        self.config = config
        self.root = (self.bench_root / config["vendor_dir"]).resolve()
        self.omg = Path(config.get("omg_dir") or self.bench_root / "vendor/OMG/OMG").resolve()
        archives = [
            (self.bench_root / "vendor/OmniHM_bench_code_20260927.tar.gz", ARCHIVE_SHA),
            (self.bench_root / "vendor/OMG_code_20260927.tar.gz", OMG_ARCHIVE_SHA),
        ]
        for p, expected in archives:
            if not p.is_file() or sha256(p) != expected:
                raise ValueError("Designated reference archive missing or altered: " + str(p))
        self.verify_sources(self.root)
        self.verify_sources(self.omg)
        sys.path[:0] = [
            str(self.bench_root / "vendor/python"),
            str(self.omg / "src"),
            str(self.root),
        ]

    @staticmethod
    def verify_sources(root):
        manifest = json.loads((root / "PACKAGE_MANIFEST_YTH.json").read_text())
        files = manifest.get(
            "source_files", manifest.get("files", manifest.get("included_files", []))
        )
        if isinstance(files, dict):
            files = [dict(path=k, **v) for k, v in files.items()]
        checked = 0
        for r in files:
            path = r.get("path")
            if not path or not path.endswith(".py"):
                continue
            p = root / path
            if not p.is_file() or sha256(p) != r["sha256"]:
                raise ValueError("Official source hash changed: " + str(p))
            checked += 1
        if not checked:
            raise ValueError("No reference source files verified")

    def modules(self):
        spec = importlib.util.spec_from_file_location(
            "hfd_designated_omnihm_metrics", self.root / "metrics.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        from omg.benchmarks.metrics import distribution, text, tracking
        from omg.generation.metrics import physical

        return module, distribution, text, tracking, physical

    def missing(self, tracker=True):
        required = {
            "evaluator_checkpoint": self.config.get("evaluator_checkpoint"),
            "t5_path": self.config.get("t5_path"),
        }
        if tracker:
            required.update(
                robot_xml=self.config.get("robot_xml"),
                tracking_onnx=self.config.get("tracking_onnx"),
            )
        return [k for k, v in required.items() if not v or not Path(v).exists()]

    def evaluate(self, generated, reference, condition, output, *, tracker_mode=None, device="cpu"):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        mode = tracker_mode or self.config.get("tracker_mode", "skip")
        missing = self.missing(tracker=mode != "skip")
        if missing:
            result = dict(
                status="unavailable",
                metrics={k: None for k in COLUMNS},
                na_reasons={
                    k: "Missing designated artifacts: " + ", ".join(missing) for k in COLUMNS
                },
                numerical_substitution_used=False,
            )
            write_json(output / "motion_quality.json", result)
            return result
        cfg = self.config
        if (output / "official").exists() and any((output / "official").iterdir()):
            stamp = str(time.time_ns())
            (output / "official").rename(output / ("official_previous_" + stamp))
            if (output / "official.log").exists():
                (output / "official.log").rename(output / ("official_previous_" + stamp + ".log"))
        requested_device = device
        visible_device = None
        if device.startswith("cuda:"):
            visible_device = str(int(device.split(":")[1]))
            device = "cuda"
        options = {
            "task": "text",
            "generated-path": str(Path(generated).resolve()),
            "reference-path": str(Path(reference).resolve()),
            "condition-path": str(Path(condition).resolve()),
            "output-dir": str(output.resolve() / "official"),
            "omg-root": str(self.omg),
            "expected-frames": 0,
            "expected-fps": 30,
            "device": device,
            "batch-size": 32,
            "validate-only": 0,
            "kinematics-path": str(self.omg / "assets/robots/g1/g1_kinematics.json"),
            "contact-height-threshold": 0.12,
            "contact-penetration-tolerance": 0.02,
            "evaluator-checkpoint": cfg["evaluator_checkpoint"],
            "motion-key": "body_pos_local",
            "t5-model": cfg["t5_path"],
            "text-cache-dir": str(output.resolve() / "text_cache"),
            "text-batch-size": 16,
            "seed": 0,
            "beat-direction": "music_to_motion",
            "beat-threshold": 0.5,
            "sigma-frames": 3,
            "min-motion-beat-distance-seconds": 0.25,
            "tracker-mode": mode,
            "tracker-artifact": cfg.get("tracker_artifact", str(output / "unused.npz")),
            "holomotion-onnx": cfg.get("tracking_onnx") or str(self.omg / "missing.onnx"),
            "tracker-robot-xml": cfg.get("robot_xml")
            or str(self.omg / "assets/holomotion/g1_29dof/scene_29dof.xml"),
            "tracker-target-fps": 50,
            "tracker-providers": "TensorrtExecutionProvider,CUDAExecutionProvider",
            "tracker-control-substeps": 10,
            "tracker-action-clip": 10,
            "tracker-steps": 0,
        }
        execution = cfg.get("execution", "original")
        fk_chunk_size = int(cfg.get("fk_chunk_size", 16))
        if execution == "official_batched_fk":
            command = [
                sys.executable,
                str(self.bench_root / "tools/run_official_batched.py"),
                "--official",
                str(self.root / "evaluate.py"),
                "--omg-src",
                str(self.omg / "src"),
                "--fk-chunk-size",
                str(fk_chunk_size),
            ]
        elif execution == "original":
            command = [sys.executable, str(self.root / "evaluate.py")]
        else:
            raise ValueError("Unknown official execution mode: " + str(execution))
        for key, value in options.items():
            command.extend(["--" + key, str(value)])
        env = dict(os.environ)
        if visible_device is not None:
            env["CUDA_VISIBLE_DEVICES"] = visible_device
        env["PYTHONPATH"] = os.pathsep.join(
            [
                str(self.omg / "src"),
                str(self.bench_root / "vendor/python"),
                env.get("PYTHONPATH", ""),
            ]
        )
        with (output / "official.log").open("w") as log:
            run = subprocess.run(
                command, cwd=self.omg, env=env, stdout=log, stderr=subprocess.STDOUT
            )
        write_json(
            output / "invocation.json",
            dict(
                command=command,
                returncode=run.returncode,
                requested_device=requested_device,
                child_device=device,
                cuda_visible_devices=env.get("CUDA_VISIBLE_DEVICES"),
                execution=execution,
                fk_chunk_size=fk_chunk_size if execution == "official_batched_fk" else None,
                official_fk_source_sha256=sha256(self.omg / "src/omg/benchmarks/runners/common.py"),
                execution_wrapper_sha256=sha256(
                    Path(__file__).resolve().parents[1] / "official_execution.py"
                )
                if execution == "official_batched_fk"
                else None,
                generated_sha256=sha256(generated),
                reference_sha256=sha256(reference),
                condition_sha256=sha256(condition),
            ),
        )
        paper = output / "official/paper_metrics.json"
        if run.returncode or not paper.is_file():
            result = dict(
                status="failed",
                metrics={k: None for k in COLUMNS},
                na_reasons={k: "Designated evaluator failed; see official.log" for k in COLUMNS},
            )
        else:
            payload = json.loads(paper.read_text())
            if payload["columns"] != list(COLUMNS):
                raise ValueError("Official column contract changed")
            result = dict(
                status="complete" if payload["complete"] else "partial",
                official=payload,
                metrics=dict(zip(payload["columns"], payload["values"])),
                numerical_substitution_used=False,
                na_reasons={
                    name: "Designated tracker unavailable, skipped, or not canonical; see official metrics.json and invocation.json"
                    for name, value in zip(payload["columns"], payload["values"])
                    if value is None
                },
            )
        write_json(output / "motion_quality.json", result)
        return result

    def fixture(self):
        """Kernel parity fixture only. Synthetic features are NEVER model results."""
        import torch

        module, dist, text, tracking, physical = self.modules()
        rng = np.random.default_rng(127)
        real = rng.normal(size=(64, 8))
        gen = 0.3 * real + 0.7 * np.roll(real, 1, axis=0) + 0.15 * rng.normal(size=real.shape)
        ref = rng.normal(size=(2, 20, 30, 3)).astype(np.float32)
        pred = ref + 0.001 * rng.normal(size=ref.shape).astype(np.float32)
        source = {
            "FID": dist.motion_fid(real, gen),
            "Matching": text.matching_score(gen, real),
            **{f"R@{i + 1}": float(v) for i, v in enumerate(text.r_precision(gen, real, 3))},
            "Diversity": dist.diversity(gen, 300, 0),
            "MPJPE": tracking.mpjpe(pred, ref),
            "g-MPJPE": tracking.g_mpjpe(pred, ref),
            "E_vel": tracking.e_vel(pred, ref),
            "E_acc": tracking.e_acc(pred, ref),
        }
        body = torch.tensor(ref)
        valid = torch.ones((2, 20), dtype=torch.bool)
        source["Jerk"] = float(physical.body_jerk_mean(body_pos_w=body, valid=valid, fps=30.0))
        soles = torch.zeros((2, 20, 4, 3))
        soles[..., 2] = 0.05
        soles[:, :, 0, 0] = torch.arange(20) * 0.001
        source["C-Slide"] = float(
            physical.contact_sliding_speed(
                sole_points=soles,
                sole_radii=torch.zeros(4),
                valid=valid,
                fps=30.0,
                contact_height_threshold=0.12,
                contact_penetration_tolerance=0.02,
                sole_foot_ids=torch.tensor([0, 0, 1, 1]),
            )
        )
        q = np.zeros((2, 20, 36), np.float32)
        q[:, :, 3] = 1
        q[:, :, 2] = 0.8
        q[1, :12, 2] = 0.1
        xml = str(self.omg / "assets/holomotion/g1_29dof/scene_29dof.xml")
        fall, limits = module._tracker_failure_flags(q, np.ones((2, 20), bool), robot_xml=xml)
        source["Fall"] = 100 * float(fall.mean())
        source["J-Limit"] = 100 * float(limits.mean())

        return dict(
            scope="synthetic_kernel_fixture_not_experiment",
            metrics=source,
            all_14_finite=all(np.isfinite(source[k]) for k in COLUMNS),
            feature_encoder_parity="N/A: learned evaluator checkpoint not supplied",
            source_hashes={
                "OmniHM/metrics.py": sha256(self.root / "metrics.py"),
                "OMG/distribution.py": sha256(
                    self.omg / "src/omg/benchmarks/metrics/distribution.py"
                ),
                "OMG/text.py": sha256(self.omg / "src/omg/benchmarks/metrics/text.py"),
                "OMG/tracking.py": sha256(self.omg / "src/omg/benchmarks/metrics/tracking.py"),
                "OMG/physical.py": sha256(self.omg / "src/omg/generation/metrics/physical.py"),
            },
        )
