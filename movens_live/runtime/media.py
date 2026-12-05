import av
import numpy as np
from PIL import Image, ImageOps


def audio_packets(wave, sample_rate=16000):
    """0.6 s rolling context, advanced by 0.4 s; pad only the final packet."""
    width, stride = round(0.6 * sample_rate), round(0.4 * sample_rate)
    for index, stop in enumerate(range(width, max(width + 1, len(wave) + stride), stride)):
        piece = wave[max(0, stop - width) : stop]
        yield index, stop / sample_rate, np.pad(piece, (0, width - len(piece)))


class VideoFrames:
    """Select the latest decoded frame at or before each 5 Hz timestamp."""

    def __init__(self, path):
        self.container = av.open(str(path))
        self.frames = iter(self.container.decode(video=0))
        self.next = next(self.frames, None)
        self.current = None

    def at(self, seconds):
        while (
            self.next is not None and float(self.next.pts * self.next.time_base) <= seconds + 1e-7
        ):
            self.current = self.next
            self.next = next(self.frames, None)
        if self.current is None:
            return np.zeros((224, 224, 3), np.uint8)
        return np.asarray(
            ImageOps.fit(self.current.to_image(), (224, 224), method=Image.Resampling.BILINEAR)
        )

    def packet(self, index):
        times = [0.0, 0.2, 0.4, 0.6] if index == 0 else [0.4 + index * 0.4, 0.6 + index * 0.4]
        return np.stack([self.at(t) for t in times])

    def close(self):
        self.container.close()
