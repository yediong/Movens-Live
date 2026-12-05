from __future__ import annotations
import random
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import numpy as np
import torch
from torch.utils.data import Dataset


def single_pass_enabled(cfg):
    return (
        int(getattr(cfg, "stage", 0)) == 2
        and getattr(cfg, "stage2_sampling_policy", "single_pass") == "single_pass"
    )


def stage2_flow_batch(sampler, *, batch_size, active_rows, action_shape, device):
    if not 0 <= active_rows <= batch_size:
        raise ValueError("Active action rows exceed nominal batch")
    batch = sampler.sample_like(
        torch.empty((batch_size, *action_shape), device=device, dtype=torch.float32)
    )
    return replace(
        batch,
        sigmas=batch.sigmas[:active_rows],
        noise=batch.noise[:active_rows],
        delay=None if batch.delay is None else batch.delay[:active_rows],
    )


class SinglePassSources(Dataset):
    def __init__(self, dataset, seed):
        self.dataset, self.seed = (dataset, int(seed))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if index == -1:
            return {"_stage2_padding": True, "steps": [], "source_id": "__stage2_padding__"}
        if not 0 <= index < len(self):
            raise IndexError(index)
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        seed = (self.seed * 1000003 + int(index) * 97409) % 2**32
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.default_generator.manual_seed(seed)
            return dict(self.dataset[index], _stage2_dataset_index=int(index))
        finally:
            random.setstate(rng[0])
            np.random.set_state(rng[1])
            torch.set_rng_state(rng[2])


def allocate_quotas(counts, motion=0.7, transition=0.2):
    counts = torch.as_tensor(counts, dtype=torch.long, device="cpu")
    if counts.ndim != 2 or counts.shape[1] != 3 or bool((counts < 0).any()):
        raise ValueError("Expected nonnegative [world, 3] stratum counts")
    if not (0 < motion < 1 and 0 < transition and (motion + transition < 1)):
        raise ValueError("Invalid stage-2 target proportions")
    totals = counts.sum(0).tolist()
    desired = [
        totals[0],
        min(totals[1], round(totals[0] * transition / motion)),
        min(totals[2], round(totals[0] * (1 - motion - transition) / motion)),
    ]
    if totals[0] == 0:
        desired = totals
    quotas = torch.zeros_like(counts)
    for kind, total in enumerate(totals):
        if not total:
            continue
        numerators = counts[:, kind] * desired[kind]
        quotas[:, kind] = numerators // total
        left = desired[kind] - int(quotas[:, kind].sum())
        order = sorted(range(len(counts)), key=lambda r: (-int(numerators[r] % total), r))
        for rank in order[:left]:
            quotas[rank, kind] += 1
    assert bool((quotas <= counts).all())
    return quotas


def unique_replay_order(groups, quotas, generator):
    indices, kinds = ([], [])
    for kind, (group, count) in enumerate(zip(groups, quotas)):
        count = int(count)
        if not 0 <= count <= len(group):
            raise ValueError("Unique quota exceeds available windows")
        picked = torch.randperm(len(group), generator=generator)[:count].tolist()
        indices.extend((group[i] for i in picked))
        kinds.extend([kind] * count)
    shuffle = torch.randperm(len(indices), generator=generator).tolist()
    return (
        [indices[i] for i in shuffle],
        torch.tensor([kinds[i] for i in shuffle], dtype=torch.long),
    )


@contextmanager
def cpu_lookahead(items, prepare, *, enabled=True):
    if not enabled:
        yield (prepare(item) for item in items)
        return
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="movens-stage2-cpu")
    iterator = iter(items)
    future = None

    def batches():
        nonlocal future
        try:
            first = next(iterator)
        except StopIteration:
            return
        future = executor.submit(prepare, first)
        while future is not None:
            current = future.result()
            try:
                item = next(iterator)
            except StopIteration:
                future = None
            else:
                future = executor.submit(prepare, item)
            yield current

    try:
        yield batches()
    finally:
        if future is not None:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)


def pin_tensors(batch):
    return {
        key: value.pin_memory() if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def to_device(batch, device):
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def pack_frozen_audio(steps):
    template = next((s for s in steps if s is not None), None)
    if template is None:
        raise ValueError("Cannot pack all-padding audio")
    ids, masks = ([], [])
    for step in steps:
        row = template if step is None else step
        tokens = torch.as_tensor(row["stream_input_ids"], dtype=torch.long).reshape(-1)
        mask = (
            torch.zeros_like(tokens)
            if step is None
            else torch.as_tensor(row["stream_attention_mask"], dtype=torch.long).reshape(-1)
        )
        if tokens.shape != mask.shape:
            raise ValueError("Qwen ids/mask shapes differ")
        ids.append(tokens)
        masks.append(mask)
    output = {
        "stream_input_ids": torch.nn.utils.rnn.pad_sequence(ids, batch_first=True),
        "attention_mask": torch.nn.utils.rnn.pad_sequence(masks, batch_first=True),
    }
    for key, dtype, inert_zero in (
        ("stream_input_features", torch.float32, True),
        ("stream_feature_attention_mask", torch.long, False),
    ):
        template_value = torch.as_tensor(template[key])
        rows = [
            torch.as_tensor(s[key])
            if s is not None
            else torch.zeros_like(template_value)
            if inert_zero
            else template_value
            for s in steps
        ]
        if any((r.shape != template_value.shape for r in rows)):
            raise ValueError(f"Qwen source rows have inconsistent {key} shapes")
        output[key] = torch.stack(rows).to(dtype=dtype)
    return output
