import fcntl
import json
import os
import socket
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from movens_live.data.full_duplex_timing import MOTION_FPS
from movens_live.data.joints import JOINT_NAMES

from .controller import controller

PHYSICS_HZ = 200


class Physics:
    def __init__(self, sim):
        self.env = sim.sim_env
        self.dt = sim.sim_dt
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.job = None
        self.poses = []
        self.times = []
        self.start_time = None
        self.env.elastic_band.point = self.env.elastic_band.point.astype(float)
        self.env.check_fall = self._check_height
        model = self.env.mj_model
        joints = [int(model.joint(name).qposadr[0]) for name in JOINT_NAMES]
        self.order = np.array(joints + list(range(7)))

    def _check_height(self):
        height = self.env.mj_data.qpos[2]
        if not np.isfinite(height) or height < 0.2:
            raise RuntimeError(f"G1 fell in simulation at {self.env.mj_data.time:.3f} s")

    def _pose(self):
        return self.env.mj_data.qpos[self.order].astype(np.float32)

    def advance(self):
        tick = 0
        deadline = time.monotonic()
        while not self.stop.is_set():
            with self.lock:
                self.env.sim_step()
                if self.start_time is not None and tick % (PHYSICS_HZ // MOTION_FPS) == 0:
                    self.times.append(self.env.mj_data.time - self.start_time)
                    self.poses.append(self._pose())
            tick += 1
            deadline += self.dt
            self.stop.wait(max(0.0, deadline - time.monotonic()))

    def check(self):
        if self.job is not None and self.job.done():
            self.job.result()
            raise RuntimeError("Physics loop stopped")

    def start(self, ctl):
        for height in np.linspace(1.0, 0.82, 81):
            self.check()
            with self.lock:
                self.env.elastic_band.point[2] = height
            time.sleep(0.02)
        with self.lock:
            self.env.elastic_band.enable = False
        time.sleep(0.1)
        ctl.key(b"]")
        ctl.wait(ctl.balanced, 10)
        time.sleep(4)
        ctl.key(b"\n")
        time.sleep(0.25)
        self.check()
        with self.lock:
            self.start_time = self.env.mj_data.time
            return self._pose()

    def state(self):
        self.check()
        with self.lock:
            return {"time": self.env.mj_data.time - self.start_time, "pose": self._pose().tolist()}


def serve(link, channel, physics, ctl, output):
    initial = physics.start(ctl)
    link.sendall(b'{"ready":true}\n')
    for line in channel:
        command = json.loads(line)
        ctl.check()
        physics.check()
        if command == "stop":
            time.sleep(1.0)
            physics.check()
            ctl.check()
            if not ctl.frames:
                raise RuntimeError("No motion reached the controller. Check controller.log")
            with physics.lock:
                motion = np.asarray(physics.poses)
                times = np.asarray(physics.times)
            np.save(output / "motion.npy", motion)
            np.save(output / "time.npy", times)
            result = {"frames": len(motion), "received": ctl.frames, "duration": times[-1]}
            link.sendall(json.dumps(result).encode() + b"\n")
            return
        if command == "state":
            reply = physics.state()
        else:
            ctl.send(command, initial)
            reply = {"time": physics.state()["time"]}
        link.sendall(json.dumps(reply, allow_nan=False).encode() + b"\n")


def main():
    from gear_sonic.utils.mujoco_sim.base_sim import BaseSimulator
    from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig

    root, output = map(Path, sys.argv[1:3])
    lock_path = Path(tempfile.gettempdir()) / f"movens-sim-{os.getuid()}.lock"
    with lock_path.open("a") as lock, socket.socket(fileno=int(sys.argv[3])) as link:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = SimLoopConfig(
            enable_onscreen=False,
            enable_offscreen=False,
            sim_frequency=PHYSICS_HZ,
            verbose=False,
            interface="sim",
        ).load_wbc_yaml()
        config.update(
            INTERFACE="lo",
            DOMAIN_ID=0,
            ENABLE_ONSCREEN=False,
            ENABLE_OFFSCREEN=False,
            ENABLE_ELASTIC_BAND=True,
            PRINT_SCENE_INFORMATION=False,
            USE_JOYSTICK=0,
        )
        sim = BaseSimulator(config=config, env_name="default", onscreen=False, offscreen=False)
        try:
            physics = Physics(sim)
            with ThreadPoolExecutor(max_workers=1) as pool:
                physics.job = pool.submit(physics.advance)
                try:
                    with controller(root, output) as ctl, link.makefile("rb") as channel:
                        serve(link, channel, physics, ctl, output)
                finally:
                    physics.stop.set()
        finally:
            sim.close()


if __name__ == "__main__":
    main()
