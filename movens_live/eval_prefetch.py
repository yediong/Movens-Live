from collections import deque
import threading
import time


def batch_bytes(value):
    if hasattr(value, "numel") and hasattr(value, "element_size"):
        if getattr(getattr(value, "device", None), "type", "cpu") != "cpu":
            raise ValueError("Evaluation prefetch must contain CPU tensors only")
        return value.numel() * value.element_size()
    if hasattr(value, "nbytes"):
        return int(value.nbytes)
    if isinstance(value, dict):
        return sum((batch_bytes(v) for v in value.values()))
    if isinstance(value, (tuple, list)):
        return sum((batch_bytes(v) for v in value))
    return 0


class EvaluationCPUPrefetch:
    def __init__(self, iterator, max_sources, max_bytes=2 * 1024**3):
        self.iterator = iterator
        self.max_sources = max_sources
        self.max_bytes = max(int(max_bytes), 1)
        self.queue = deque()
        self.bytes = 0
        self.sources_ready = 0
        self.sources_consumed = 0
        self.finished = False
        self.stopped = False
        self.error = None
        self.started = time.monotonic()
        self.finished_at = None
        self.condition = threading.Condition()
        self.thread = threading.Thread(
            target=self._fill, name="movens-eval-cpu-prefetch", daemon=True
        )
        self.thread.start()

    def _fill(self):
        count = 0
        try:
            while self.max_sources < 0 or count < self.max_sources:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopped or self.bytes < self.max_bytes)
                    if self.stopped:
                        return
                try:
                    batch = next(self.iterator)
                except StopIteration:
                    break
                sources = batch["sources"]
                if self.max_sources >= 0:
                    sources = sources[: self.max_sources - count]
                if not sources:
                    continue
                batch = dict(batch, sources=sources)
                size = batch_bytes(batch)
                with self.condition:
                    self.condition.wait_for(
                        lambda size=size: self.stopped
                        or not self.queue
                        or self.bytes + size <= self.max_bytes
                    )
                    if self.stopped:
                        return
                    self.queue.append((batch, size))
                    self.bytes += size
                    count += len(sources)
                    self.sources_ready += len(sources)
                    self.condition.notify_all()
        except BaseException as error:
            self.error = error
        finally:
            with self.condition:
                self.finished = True
                self.finished_at = time.monotonic()
                self.condition.notify_all()

    def __iter__(self):
        return self

    def __next__(self):
        with self.condition:
            self.condition.wait_for(lambda: self.queue or self.finished or self.stopped)
            if self.error is not None:
                raise RuntimeError("CPU validation prefetch failed") from self.error
            if not self.queue:
                raise StopIteration
            batch, size = self.queue.popleft()
            self.bytes -= size
            self.sources_consumed += len(batch["sources"])
            self.condition.notify_all()
            return batch

    def wait_ready(self, timeout=None):
        with self.condition:
            self.condition.wait_for(lambda: self.queue or self.finished, timeout=timeout)
            return bool(self.queue) and self.error is None

    def snapshot(self):
        with self.condition:
            return dict(
                sources_ready=self.sources_ready - self.sources_consumed,
                bytes_ready=self.bytes,
                complete=self.finished and self.error is None,
                cpu_prepare_seconds=(self.finished_at or time.monotonic()) - self.started,
            )

    def close(self):
        with self.condition:
            self.stopped = True
            self.queue.clear()
            self.bytes = 0
            self.condition.notify_all()
