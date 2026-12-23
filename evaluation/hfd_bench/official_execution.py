"""Memory-bounded execution of the designated, unchanged FK function.

Only the independent sample dimension is partitioned. Input order, frames,
normalization, coordinate transforms, encoder batches and metric functions stay
unchanged. Returned CPU tensors are staged by the original encoder helper.
"""

from functools import wraps


def batched_official_fk(original, chunk_size=16):
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("FK chunk size must be a positive integer")

    @wraps(original)
    def wrapped(qpos_36, motion_key, *, kinematics):
        import torch

        if qpos_36.shape[0] == 0:
            return original(qpos_36, motion_key, kinematics=kinematics).detach().cpu()
        chunks = []
        with torch.inference_mode():
            for start in range(0, qpos_36.shape[0], chunk_size):
                value = original(
                    qpos_36[start : start + chunk_size], motion_key, kinematics=kinematics
                )
                chunks.append(value.detach().cpu())
        return torch.cat(chunks, dim=0)

    return wrapped
