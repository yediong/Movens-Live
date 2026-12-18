import av
import numpy as np
from PIL import Image, ImageOps


def audio_packets(wave, sample_rate=16000):
    width, stride = round(0.6 * sample_rate), round(0.4 * sample_rate)
    for index, stop in enumerate(range(width, max(width + 1, len(wave) + stride), stride)):
        piece = wave[max(0, stop - width) : stop]
        yield index, stop / sample_rate, np.pad(piece, (0, width - len(piece)))


class VideoFrames:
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


def read_audio(path):
    from math import gcd

    import soundfile as sf
    from scipy.signal import resample_poly

    wave, sr = sf.read(path, dtype="float32", always_2d=True)
    if not len(wave) or not np.isfinite(wave).all():
        raise ValueError("Input audio must be nonempty and finite")
    wave = wave.mean(axis=1)
    divisor = gcd(sr, 16000)
    if sr != 16000:
        wave = resample_poly(wave, 16000 // divisor, sr // divisor).astype(np.float32)
    return wave


def write_speech(output, answers, frames):
    import soundfile as sf

    from .speech_worker import schedule_speech

    segments = schedule_speech(answers)
    length = max(round(frames / 50 * 24000), max((x["end"] for x in segments), default=0))
    playback = np.zeros(length, np.float32)
    for segment in segments:
        audio, _ = sf.read(output / "utterances" / segment["path"], dtype="float32")
        playback[segment["start"] : segment["end"]] = audio[
            segment["source_start"] : segment["source_end"]
        ]
    sf.write(output / "speech.wav", playback, 24000, subtype="FLOAT")
    return segments
