import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from movens_live.data.joints import JOINT_NAMES


def load_motion(path):
    motion = np.load(path, allow_pickle=False)
    if motion.ndim != 2 or motion.shape[1] != 36 or not len(motion):
        raise ValueError("Expected non-empty motion with shape (T, 36)")
    motion = motion.astype(np.float64)
    lengths = np.linalg.norm(motion[:, 32:], axis=1, keepdims=True)
    if not np.isfinite(motion).all() or (lengths < 1e-8).any():
        raise ValueError("Motion requires finite values and nonzero root quaternions")
    motion[:, 32:] /= lengths
    return motion


def render(motion, scene, output, *, audio=None, fps=50, width=960, height=720):
    import imageio.v2 as imageio
    import mujoco

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Frame rate must be positive and finite")
    if min(width, height) <= 0 or width % 2 or height % 2:
        raise ValueError("Video dimensions must be positive even numbers")
    model = mujoco.MjModel.from_xml_path(str(Path(scene).resolve()))
    data = mujoco.MjData(model)
    names = {model.joint(i).name for i in range(model.njnt)}
    missing = sorted(set(JOINT_NAMES) - names)
    if missing:
        raise ValueError(f"Scene is missing G1 joints: {', '.join(missing)}")
    addresses = [model.joint(name).qposadr[0] for name in JOINT_NAMES]
    roots = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(roots) != 1:
        raise ValueError("Use the 29-DoF G1 scene with exactly one free root")
    root = int(model.jnt_qposadr[roots[0]])
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 2.7 * max(1, height / width), 135, -12
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames = len(motion)
    if audio:
        import soundfile as sf

        info = sf.info(audio)
        frames = max(frames, int(np.ceil(info.frames * fps / info.samplerate)))
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        silent = Path(folder) / "motion.mp4"
        with (
            mujoco.Renderer(model, height, width) as renderer,
            imageio.get_writer(silent, fps=fps, codec="libx264", macro_block_size=1) as writer,
        ):
            for pose in motion:
                data.qpos[root : root + 7] = pose[29:36]
                data.qpos[addresses] = pose[:29]
                mujoco.mj_forward(model, data)
                camera.lookat[:] = pose[29:32]
                renderer.update_scene(data, camera)
                frame = renderer.render()
                writer.append_data(frame)
            for _ in range(frames - len(motion)):
                writer.append_data(frame)
        if not silent.is_file() or not silent.stat().st_size:
            raise RuntimeError("FFmpeg did not produce a video")
        if audio:
            import imageio_ffmpeg

            muxed = Path(folder) / "with-audio.mp4"
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-loglevel",
                    "error",
                    "-i",
                    str(silent),
                    "-i",
                    str(audio),
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-af",
                    "apad",
                    "-t",
                    str(frames / fps),
                    "-movflags",
                    "+faststart",
                    str(muxed),
                ],
                check=True,
            )
            muxed.replace(output)
        else:
            shutil.move(silent, output)
    return output


def main():
    parser = argparse.ArgumentParser(description="Render 36D Movens-Live motion on Unitree G1.")
    parser.add_argument("--motion", required=True)
    parser.add_argument(
        "--scene", required=True, help="MuJoCo XML with a free root and 29 named joints"
    )
    parser.add_argument("--audio", help="Optional speech waveform")
    parser.add_argument("--output", default="outputs/demo.mp4")
    parser.add_argument("--fps", type=float, default=50)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()
    args.motion = load_motion(args.motion)
    print(render(**vars(args)))


if __name__ == "__main__":
    main()
