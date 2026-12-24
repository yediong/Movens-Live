import json
import subprocess

import numpy as np
from PIL import Image, ImageOps


class FrameReader:
    def __init__(self, path, ffmpeg="ffmpeg"):
        self.path = path
        self.ffmpeg = ffmpeg
        self.index = -1
        self.frame = None

    def __enter__(self):
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "json",
                str(self.path),
            ],
            capture_output=True,
            check=True,
            timeout=30,
        )
        info = json.loads(result.stdout)["streams"][0]
        self.shape = (info["width"], info["height"])
        self.size = info["width"] * info["height"] * 3
        if self.size > 32 * 2**20:
            raise ValueError("native frame exceeds decode memory budget")
        self.process = subprocess.Popen(
            [
                self.ffmpeg,
                "-v",
                "error",
                "-threads",
                "2",
                "-i",
                str(self.path),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-threads",
                "1",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        return self

    def get(self, index):
        if index < self.index:
            raise ValueError("sequential decoder cannot seek backwards")
        while self.index < index:
            raw = self.process.stdout.read(self.size)
            if len(raw) != self.size:
                raise ValueError("video ended before requested real frame")
            self.index += 1
            if self.index == index:
                self.frame = np.asarray(
                    ImageOps.pad(
                        Image.frombytes("RGB", self.shape, raw), (224, 224), color=(0, 0, 0)
                    )
                ).copy()
        return self.frame

    def __exit__(self, *args):
        self.process.stdout.close()
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)
