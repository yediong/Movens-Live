from pathlib import Path

import os
import json
import subprocess
import sys

import numpy as np

RENDERER = "HFD/scripts/infer/render_hfd_motion.py"

CAMERA = dict(
    views=1,
    azimuth=135,
    elevation=-15,
    distance=3.0,
    lookat="root_xyz_each_frame",
    angle_and_distance_fixed=True,
)


def render_generated(bench, source, output, fps=10, width=640, height=480):
    bench = Path(bench)
    target = Path(output)
    target.mkdir(exist_ok=True, parents=True)
    script = bench.parent / "scripts/infer/render_hfd_motion.py"
    xml = (
        Path(os.environ.get("HFD_GMR_ROOT", "external/GMR"))
        / "assets/unitree_g1/g1_mocap_29dof.xml"
    )
    if not script.exists() or not xml.exists():
        raise FileNotFoundError("Automatic-inference renderer/GMR XML is missing")
    if width != 640 or height != 480:
        raise ValueError("Use the automatic-inference renderer's native 640x480 image")
    receipt_path = target / "render.json"
    if receipt_path.exists() and (target / "motion.mp4").exists():
        receipt = json.loads(receipt_path.read_text())
        if (
            receipt.get("renderer") != RENDERER
            or receipt.get("render_fps") != fps
            or receipt.get("camera") != CAMERA
        ):
            raise ValueError(
                "Existing video uses another renderer/camera; use a separate output directory"
            )
        return receipt
    with np.load(source["reference_features"], allow_pickle=False) as z:
        q = z["qpos"]
        times = z["times"]
        until = z["until"]
        meta = json.loads(str(z["metadata"]))
    if meta.get("provenance", {}).get("kind") != "generated_baseline":
        raise ValueError("Only generated baseline sessions are accepted")
    if fps <= 0 or 50 % fps or fps < 5:
        raise ValueError("Render at >=5FPS using an integer divisor of native 50Hz")
    if len(q) != len(times) or len(times) != len(until) or abs(times[0]) > 1e-7:
        raise ValueError("Generated motion must start at time zero")
    if not np.allclose(np.diff(times), 0.02, atol=2e-6, rtol=0) or not np.allclose(
        until - times, 0.02, atol=2e-6, rtol=0
    ):
        raise ValueError("Do not retime/interpolate missing reference samples")
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

    import mujoco
    import imageio_ffmpeg

    model = mujoco.MjModel.from_xml_path(str(xml))
    names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(model.njnt)
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
    ]
    canonical = json.loads(
        (bench.parent / "vendor/OMG/assets/robots/g1/g1_kinematics.json").read_text()
    )["joint_order"]
    if len(names) != 29 or set(names) != set(canonical):
        raise ValueError("GMR/G1 canonical joint names disagree")

    permutation = [canonical.index(name) for name in names]
    motion = np.concatenate([q[:, 7:][:, permutation], q[:, :3], q[:, 3:7]], axis=1)
    np.save(target / "motion.npy", motion.astype(np.float32))
    bindir = target / "bin"
    bindir.mkdir(exist_ok=True)
    ffmpeg = bindir / "ffmpeg"
    if not ffmpeg.exists():
        ffmpeg.symlink_to(imageio_ffmpeg.get_ffmpeg_exe())
    env = os.environ.copy()
    env.update(
        MUJOCO_GL="osmesa",
        PYOPENGL_PLATFORM="osmesa",
        LP_NUM_THREADS="2",
        PATH=str(bindir) + os.pathsep + env.get("PATH", ""),
    )
    env.pop("PYTHONPATH", None)
    command = [
        os.environ.get("HFD_GMR_PYTHON", sys.executable),
        str(script),
        "--motion-dir",
        str(target),
        "--xml-path",
        str(xml),
        "--dof-order",
        "mujoco",
        "--source-fps",
        "50",
        "--target-fps",
        str(fps),
    ]
    with (target / "render.log").open("w") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    video = target / "motion.mp4"
    (target / "reference_motion.mp4").replace(video)
    subprocess.run(
        [
            str(ffmpeg),
            "-v",
            "error",
            "-y",
            "-ss",
            "1",
            "-i",
            str(video),
            "-frames:v",
            "1",
            str(target / "preview.jpg"),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    indices = np.arange(0, len(q), 50 // fps)
    receipt = dict(
        source="generated_baseline",
        session_id=source["session_id"],
        id=source["id"],
        video=str(video),
        source_fps=50,
        render_fps=fps,
        frames=len(indices),
        video_duration=len(indices) / fps,
        actual_GT_until=float(until[-1]),
        width=640,
        height=480,
        views=["same_single_view_as_automatic_inference"],
        camera=CAMERA,
        renderer=RENDERER,
        renderer_script=str(script),
        renderer_command=command,
        robot_assets=str(xml),
        frame_times=times[indices].tolist(),
        action_names_visible=False,
        GT_boundaries_visible=False,
        audio_included=False,
        no_interpolation=True,
    )
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
    return receipt
