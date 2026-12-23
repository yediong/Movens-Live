import numpy as np

from .task_rules import mask_spans

STANDARD = dict(
    distance=0.5,
    local_factor=1.0,
    neutral_margin=0.1,
    min_duration=0.2,
    close_gap=0.12,
    neutral_ratio=0.7,
)

RECOVERY = dict(
    mode="selected", local=1.0, neutral=0.1, ratio=0.7, min_duration=0.2, close_gap=0.12
)


def supported_best(cache, parameters=RECOVERY):
    """Choose the lowest-error coarse candidate, then require actual local task evidence."""
    items = cache["matches"][parameters["mode"]]
    if not items:
        return [], None
    m = min(items, key=lambda item: item["error"])
    a = m["start_index"]
    z = a + m["length"]
    local = np.asarray(m["local_error"])
    neutral = np.asarray(m["neutral_error"])
    support = (local <= parameters["local"]) & (neutral >= parameters["neutral"])
    support &= np.asarray(m["reference_neutral_error"]) >= parameters["neutral"]
    support &= neutral >= local * parameters["ratio"]
    val = mask_spans(
        support,
        np.asarray(cache["times"])[a:z],
        np.asarray(cache["until"])[a:z],
        parameters["min_duration"],
        parameters["close_gap"],
    )
    return val, dict(
        coarse_error=m["error"],
        coarse_span=[cache["times"][a], cache["until"][z - 1]],
        local_threshold=parameters["local"],
        neutral_threshold=parameters["neutral"],
        support_frames=int(support.sum()),
    )
