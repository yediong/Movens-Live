import csv
import errno
import json
import os
import pty
import re
import subprocess
import threading
import time
from contextlib import contextmanager

import numpy as np

from movens_live.data.full_duplex_timing import ACTION_CHUNK_FRAMES, ACTION_EXEC_FRAMES, MOTION_FPS
from movens_live.data.joints import JOINT_NAMES

PREVIEW = 70
HEADER_BYTES = 1280


def stand_reference(deploy, folder):
    header = deploy / "src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp"
    angles = header.read_text().split("default_angles", 1)[1].split("};", 1)[0]
    by_name = {
        name: float(value)
        for value, name in re.findall(r"([+-]?[\d.]+),?\s*//\s*(\w+_joint)", angles)
    }
    positions = [by_name[name] for name in JOINT_NAMES]
    joints = [f"joint_{i}" for i in range(len(positions))]
    folder.mkdir(parents=True, exist_ok=True)
    for filename, columns, values in (
        ("joint_pos", joints, positions),
        ("joint_vel", joints, [0.0] * len(positions)),
        ("body_pos", ["body_0_x", "body_0_y", "body_0_z"], [0.0, 0.0, 0.78]),
        ("body_quat", ["body_0_w", "body_0_x", "body_0_y", "body_0_z"], [1.0, 0.0, 0.0, 0.0]),
    ):
        with (folder / f"{filename}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows([values] * (MOTION_FPS * 2))


def reference_packet(poses, start, previous, initial):
    plan = np.array(poses, dtype="<f4", copy=True)
    if plan.shape != (ACTION_CHUNK_FRAMES, 36) or not np.isfinite(plan).all():
        raise ValueError("Expected 30 finite G1 poses")
    norms = np.linalg.norm(plan[:, 32:], axis=1, keepdims=True)
    if np.any(norms < 1e-6):
        raise ValueError("Invalid root orientation")
    plan[:, 32:] /= norms
    if start == 0:
        n = ACTION_EXEC_FRAMES
        weight = (1 - np.cos(np.pi * np.arange(1, n + 1, dtype=np.float32) / n))[:, None] / 2
        plan[:n, :29] = (1 - weight) * initial[:29] + weight * plan[:n, :29]
        quat = plan[:n, 32:]
        q0 = initial[32:] / np.linalg.norm(initial[32:])
        quat[quat @ q0 < 0] *= -1
        quat[:] = (1 - weight) * q0 + weight * quat
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    prev = initial if previous is None else previous
    sequence = np.vstack([prev[32:], plan[:, 32:]])
    dots = np.einsum("ij,ij->i", sequence[1:], sequence[:-1])
    plan[:, 32:] *= np.cumprod(np.where(dots < 0, -1, 1))[:, None]
    ref = np.pad(plan, ((0, PREVIEW - len(plan)), (0, 0)), mode="edge")
    joints = ref[:, :29]
    before = joints[:1] if previous is None else previous[None, :29]
    velocity = np.diff(joints, axis=0, prepend=before) * MOTION_FPS
    arrays = (
        ("joint_pos", "f32", joints),
        ("joint_vel", "f32", velocity),
        ("body_quat_w", "f32", ref[:, 32:]),
        ("frame_index", "i64", np.arange(start, start + PREVIEW, dtype="<i8")),
        ("catch_up", "u8", np.zeros(1, dtype=np.uint8)),
    )
    fields = [{"name": name, "dtype": dtype, "shape": a.shape} for name, dtype, a in arrays]
    header = json.dumps(
        {"v": 1, "endian": "le", "count": PREVIEW, "fields": fields}, separators=(",", ":")
    )
    packet = b"pose" + header.encode().ljust(HEADER_BYTES, b"\0")
    return packet + b"".join(a.tobytes() for _, _, a in arrays), plan[ACTION_EXEC_FRAMES - 1].copy()


class Controller:
    def __init__(self, proc, master, publisher, logfile):
        self.proc, self.master, self.publisher = proc, master, publisher
        self.logfile = logfile
        self.initialized = threading.Event()
        self.balanced = threading.Event()
        self.frames = []
        self.start = 0
        self.previous = None
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        with self.logfile.open("wb") as log, os.fdopen(os.dup(self.master), "rb") as stream:
            try:
                for line in stream:
                    log.write(line)
                    if b"Init Done" in line:
                        self.initialized.set()
                    if b"transitioning to CONTROL" in line:
                        self.balanced.set()
                    match = re.search(rb"Processing \d+ frames, incoming_frame_start=(\d+)", line)
                    if match:
                        self.frames.append(int(match[1]))
            except OSError as exc:
                if exc.errno != errno.EIO:
                    raise

    def check(self):
        if self.proc.poll() is not None or not self.reader.is_alive():
            raise RuntimeError(f"Controller exited. See {self.logfile}")

    def wait(self, event, timeout):
        deadline = time.monotonic() + timeout
        while not event.wait(0.1):
            self.check()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Controller startup timed out. See {self.logfile}")

    def key(self, key):
        os.write(self.master, key)

    def send(self, poses, initial):
        packet, self.previous = reference_packet(poses, self.start, self.previous, initial)
        self.publisher.send(packet)
        self.start += ACTION_EXEC_FRAMES


@contextmanager
def controller(root, output):
    import zmq

    deploy = root / "gear_sonic_deploy"
    policy = deploy / "policy/release"
    reference = output / "reference"
    stand_reference(deploy, reference / "stand")
    with zmq.Context() as context, context.socket(zmq.PUB) as pub:
        pub.setsockopt(zmq.LINGER, 0)
        pub.setsockopt(zmq.SNDHWM, 3)
        port = pub.bind_to_random_port("tcp://127.0.0.1")
        cmd = [
            deploy / "target/release/g1_deploy_onnx_ref",
            "lo",
            policy / "model_decoder.onnx",
            reference,
            "--encoder-file",
            policy / "model_encoder.onnx",
            "--obs-config",
            policy / "observation_config.yaml",
            "--input-type",
            "zmq",
            "--zmq-host",
            "127.0.0.1",
            "--zmq-port",
            str(port),
            "--zmq-out-port",
            "0",
            "--disable-crc-check",
            "--logs-dir",
            output / "controller_logs",
        ]
        env = os.environ.copy()
        libs = [deploy / "thirdparty/unitree_sdk2/thirdparty/lib/x86_64"]
        if "TensorRT_ROOT" in env:
            libs.append(os.path.join(env["TensorRT_ROOT"], "lib"))
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [*map(str, libs), *filter(None, env.get("LD_LIBRARY_PATH", "").split(os.pathsep))]
        )
        master, slave = pty.openpty()
        try:
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=output,
                    env=env,
                    stdin=slave,
                    stdout=slave,
                    stderr=slave,
                )
            finally:
                os.close(slave)
            ctl = Controller(proc, master, pub, output / "controller.log")
            try:
                ctl.wait(ctl.initialized, 300)
                yield ctl
            finally:
                if proc.poll() is None:
                    ctl.key(b"O")
                    try:
                        proc.wait(4)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                ctl.reader.join(2)
        finally:
            os.close(master)
