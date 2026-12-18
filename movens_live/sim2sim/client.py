import json
import os
import signal
import socket
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np


class Simulation:
    def __init__(self, link, output):
        self.link = link
        self.reader = link.makefile("rb")
        self.output = output
        self.states = []
        self.timestamps = []
        self.summary = None

    def _exchange(self, command=None):
        if command is not None:
            self.link.sendall(json.dumps(command, allow_nan=False).encode() + b"\n")
        data = self.reader.readline()
        if not data:
            raise RuntimeError(f"Simulation exited. See {self.output / 'simulation.log'}")
        return json.loads(data)

    def observe(self):
        sample = self._exchange("state")
        self.timestamps.append(sample["time"])
        self.states.append(np.asarray(sample["pose"], dtype=np.float32))
        return self.states[-1]

    def track(self, plan):
        return self._exchange(plan.tolist())["time"]


def controller_paths(root, python=None):
    root = Path(root).resolve()
    python = Path(python).absolute() if python else root / ".venv_sim/bin/python"
    deploy = root / "gear_sonic_deploy"
    for path in (
        python,
        deploy / "target/release/g1_deploy_onnx_ref",
        deploy / "policy/release/model_encoder.onnx",
        deploy / "policy/release/model_decoder.onnx",
        deploy / "policy/release/observation_config.yaml",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    mesh = root / "gear_sonic/data/robot_model/model_data/g1/meshes/pelvis.STL"
    if not mesh.is_file() or mesh.stat().st_size < 200:
        raise FileNotFoundError(f"Missing G1 meshes. Run git lfs pull in {root}")
    return root, python


@contextmanager
def simulation(root, python, output, device):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[2]), str(root)])
    env["CUDA_VISIBLE_DEVICES"] = device
    env["OMP_NUM_THREADS"] = "1"
    env.pop("CYCLONEDDS_URI", None)
    parent, child = socket.socketpair()
    with parent as link, child, (output / "simulation.log").open("wb") as log:
        link.settimeout(360)
        cmd = [python, "-u", "-m", "movens_live.sim2sim.worker", root, output, str(child.fileno())]
        proc = subprocess.Popen(
            cmd,
            pass_fds=(child.fileno(),),
            env=env,
            cwd=output,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        child.close()
        peer = Simulation(link, output)
        try:
            if not peer._exchange().get("ready"):
                raise RuntimeError("Simulator startup failed")
            link.settimeout(15)
            yield peer
            peer.summary = peer._exchange("stop")
        finally:
            peer.reader.close()
            link.close()
            try:
                proc.wait(12)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        if proc.returncode:
            raise RuntimeError(f"Simulation stopped. See {output / 'simulation.log'}")
