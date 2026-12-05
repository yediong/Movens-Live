from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from contextlib import nullcontext
from queue import Queue, Empty, Full
import threading
import time


class SpeechCancelled(RuntimeError):
    pass


class UtteranceCancellation:
    def __init__(self):
        self._event = threading.Event()
        self._lock = threading.Lock()
        self.reason = None
        self.seconds = None

    def cancel(self, seconds, reason="new_confirmed_reply"):
        with self._lock:
            if not self._event.is_set():
                self.reason, self.seconds = (str(reason), float(seconds))
                self._event.set()

    def accept(self, callback):
        with self._lock:
            if self._event.is_set():
                return False
            callback()
            return True

    def is_set(self):
        return self._event.is_set()

    def check(self):
        if self.is_set():
            raise SpeechCancelled(self.reason or "speech cancelled")

    def snapshot(self):
        with self._lock:
            return dict(
                cancelled=self._event.is_set(),
                cancel_reason=self.reason,
                cancelled_at_seconds=self.seconds,
            )


class TextFeaturePipeline:
    _END = object()

    def __init__(
        self,
        factory,
        *,
        max_prefetch=2,
        context_factory=nullcontext,
        pack=lambda x: x,
        unpack=lambda x: x,
        cancel=None,
    ):
        if max_prefetch < 1:
            raise ValueError("Text prefetch must be positive")
        self.factory, self.context_factory = (factory, context_factory)
        self.pack, self.unpack, self.cancel = (pack, unpack, cancel)
        self.queue = Queue(maxsize=max_prefetch)
        self.metadata, self.final = (Future(), Future())
        self.stop = threading.Event()
        self.done = self.closed = False
        self.answer = None
        self.generated = self.consumed = self.max_depth = 0
        self.consumer_wait_seconds = self.producer_wait_seconds = 0.0
        self.executor = ThreadPoolExecutor(1, thread_name_prefix="native-text")
        self.worker = self.executor.submit(self._produce)

    def _check(self):
        if self.cancel is not None:
            self.cancel.check()
        if self.stop.is_set():
            raise SpeechCancelled("text producer closed")

    def _put(self, item):
        begin = time.monotonic()
        while True:
            self._check()
            try:
                self.queue.put(item, timeout=0.02)
                self.max_depth = max(self.max_depth, self.queue.qsize())
                self.producer_wait_seconds += time.monotonic() - begin
                return
            except Full:
                pass

    def _produce(self):
        try:
            with self.context_factory():
                self._check()
                self.answer = self.factory()
                try:
                    self._check()
                    self.metadata.set_result(self.pack(self.answer.query))
                    while True:
                        self._check()
                        piece = self.answer.pop()
                        if piece is None:
                            self.final.set_result(self.answer.result())
                            self._put(self._END)
                            return
                        self.generated += 1
                        self._put(self.pack(piece))
                finally:
                    close = getattr(self.answer, "close", None)
                    if close is not None:
                        close()
        except BaseException as exc:
            if not self.metadata.done():
                self.metadata.set_exception(exc)
            if not self.final.done():
                self.final.set_exception(exc)
            raise

    def _wait(self, future):
        while True:
            self._check()
            try:
                return future.result(timeout=0.02)
            except TimeoutError:
                continue

    @property
    def query(self):
        return self.unpack(self._wait(self.metadata))

    def pop(self):
        if self.done:
            return None
        begin = time.monotonic()
        while True:
            self._check()
            try:
                item = self.queue.get(timeout=0.02)
                break
            except Empty:
                if self.worker.done():
                    self.worker.result()
                    raise RuntimeError("Text producer ended without EOS")
        self.consumer_wait_seconds += time.monotonic() - begin
        if item is self._END:
            self.done = True
            return None
        self.consumed += 1
        return self.unpack(item)

    def result(self):
        if not self.done:
            raise RuntimeError("Text results requested before consuming EOS")
        return self.final.result()

    def partial_result(self):
        self.close()
        if self.answer is None:
            return dict(text="", ids=[], eos=False, text_complete_monotonic=None)
        return self.answer.partial_result()

    def metrics(self):
        return dict(
            text_prefetch_generated=self.generated,
            text_prefetch_consumed=self.consumed,
            text_queue_max_depth=self.max_depth,
            text_consumer_wait_seconds=self.consumer_wait_seconds,
            text_producer_backpressure_seconds=self.producer_wait_seconds,
        )

    def close(self):
        if not self.closed:
            self.closed = True
            self.stop.set()
            self.executor.shutdown(wait=True, cancel_futures=True)
        if self.worker.done():
            try:
                self.worker.result()
            except SpeechCancelled:
                pass


class NativeSpeechTrace:
    def __init__(self):
        self.start = time.monotonic()
        self.lock = threading.Lock()
        self.marks, self.values, self.cuda = ({}, {}, {})

    def mark_once(self, name, timestamp_ns=None):
        import torch

        with self.lock:
            if name in self.marks:
                return
            self.marks[name] = time.monotonic() - self.start
            if torch.cuda.is_initialized():
                event = torch.cuda.Event(enable_timing=True)
                event.record(torch.cuda.current_stream())
                self.cuda[name] = event

    def set(self, name, value):
        with self.lock:
            self.values[name] = value

    def report(self):
        result = dict(cpu_milestones_seconds=dict(self.marks), **self.values)
        pairs = {
            "first_token2wav_dit_gpu_ms": ("token2wav_first_start", "token2wav_first_end"),
            "first_vocoder_gpu_ms": ("vocoder_first_start", "vocoder_first_end"),
            "text_prefill_gpu_ms": ("text_prefill_start", "text_prefill_end"),
        }
        gpu = {}
        for key, (a, b) in pairs.items():
            if a in self.cuda and b in self.cuda:
                self.cuda[b].synchronize()
                gpu[key] = self.cuda[a].elapsed_time(self.cuda[b])
        result["cuda_stage_milliseconds"] = gpu
        return result


def record_snapshot_stream(cache, stream):
    for layer in cache.past_key_values.layers:
        for tensor in (layer.keys, layer.values):
            if getattr(tensor, "is_cuda", False):
                tensor.record_stream(stream)
    mask = cache.attention_mask
    if getattr(mask, "is_cuda", False):
        mask.record_stream(stream)
