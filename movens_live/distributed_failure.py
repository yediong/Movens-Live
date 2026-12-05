from pathlib import Path
import json
import os
import sys
import time
import traceback

_CONTEXT = {}


def update_context(**values):
    _CONTEXT.update(values)


def record_exception(error, directory, *, rank=None):
    payload = dict(
        time=time.time(),
        rank=int(os.environ.get("RANK", "0")) if rank is None else rank,
        pid=os.getpid(),
        error_type=type(error).__name__,
        error=str(error),
        context=dict(_CONTEXT),
        tensor_context=getattr(error, "movens_tensor_context", {}),
        traceback="".join(traceback.format_exception(type(error), error, error.__traceback__)),
    )
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    target = root / ("rank_%s.json" % payload["rank"])
    partial = target.with_suffix(".tmp")
    with partial.open("w") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    partial.replace(target)
    return target


def abort_distributed(error, directory):
    try:
        try:
            location = record_exception(error, directory)
            print(
                "[fatal] First worker exception saved to %s" % location, file=sys.stderr, flush=True
            )
        except Exception as record_error:
            print(
                "[fatal] Could not save worker exception: %s" % record_error,
                file=sys.stderr,
                flush=True,
            )
        traceback.print_exception(type(error), error, error.__traceback__, file=sys.stderr)
        try:
            from torch.distributed.elastic.multiprocessing.errors import get_error_handler

            get_error_handler().record_exception(error)
        except Exception:
            pass
    finally:
        try:
            stop_daemon_children()
        except Exception:
            pass
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(1)


def arm_parent_death():
    if not sys.platform.startswith("linux"):
        return False
    import ctypes
    import signal

    parent = os.getppid()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Could not set data-worker parent-death signal")
    if os.getppid() != parent:
        os.kill(os.getpid(), signal.SIGKILL)
    return True


def stop_daemon_children():
    import multiprocessing

    children = [child for child in multiprocessing.active_children() if child.daemon]
    for child in children:
        try:
            child.terminate()
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 1.0
    for child in children:
        child.join(timeout=max(0, deadline - time.monotonic()))
        if child.is_alive():
            try:
                child.kill()
            except ProcessLookupError:
                pass
