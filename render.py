import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Render 36D Movens-Live motion on Unitree G1.")
    parser.add_argument("--motion", required=True)
    parser.add_argument(
        "--scene", required=True, help="MuJoCo XML with a free root and 29 named joints"
    )
    parser.add_argument("--audio")
    parser.add_argument("--output", default="outputs/demo.mp4")
    parser.add_argument("--fps", type=float, default=50)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()
    import numpy as np
    import mujoco
    import imageio.v2 as imageio
    import subprocess
    import tempfile
    from movens_live.data.joints import JOINT_NAMES

    motion = np.load(args.motion)
    if motion.ndim != 2 or motion.shape[1] != 36:
        raise ValueError("Expected motion with shape (T, 36)")
    model = mujoco.MjModel.from_xml_path(str(Path(args.scene).resolve()))
    data = mujoco.MjData(model)
    addresses = [model.joint(name).qposadr[0] for name in JOINT_NAMES]
    roots = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    root = int(model.jnt_qposadr[roots[0]])
    model.vis.global_.offwidth, model.vis.global_.offheight = args.width, args.height
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 3.2, 135, -15
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        silent = Path(folder) / "motion.mp4"
        with (
            mujoco.Renderer(model, args.height, args.width) as renderer,
            imageio.get_writer(silent, fps=args.fps, codec="libx264", macro_block_size=1) as writer,
        ):
            for pose in motion:
                data.qpos[root : root + 7] = pose[29:36]
                data.qpos[addresses] = pose[:29]
                mujoco.mj_forward(model, data)
                camera.lookat[:] = pose[29:32]
                renderer.update_scene(data, camera)
                writer.append_data(renderer.render())
        if args.audio:
            import imageio_ffmpeg

            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-y",
                    "-i",
                    str(silent),
                    "-i",
                    args.audio,
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-af",
                    "apad",
                    "-shortest",
                    str(output),
                ],
                check=True,
            )
        else:
            import shutil

            shutil.copyfile(silent, output)
    print(output)


if __name__ == "__main__":
    main()
