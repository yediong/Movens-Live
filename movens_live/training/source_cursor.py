import collections
import hashlib
import json
import os
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset

FORMAT = "movens_committed_source_cursor_v1"


class IndexedSourceDataset(Dataset):
    def __init__(self, dataset, seed):
        self.dataset, self.seed = (dataset, int(seed))

    def __len__(self):
        return len(self.dataset)

    def __getattr__(self, name):
        if name in {"dataset", "seed"}:
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def __getitem__(self, token):
        if not isinstance(token, tuple) or len(token) != 2:
            raise TypeError("Cursor-enabled sources require an explicit (epoch,index)")
        epoch, index = map(int, token)
        if epoch < 0 or not 0 <= index < len(self):
            raise IndexError(token)
        state = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        seed = int.from_bytes(
            hashlib.blake2b(f"{self.seed}:{epoch}:{index}".encode(), digest_size=4).digest(),
            "little",
        )
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.default_generator.manual_seed(seed)
            return self.dataset[index]
        finally:
            random.setstate(state[0])
            np.random.set_state(state[1])
            torch.set_rng_state(state[2])


def published_rows(dataset):
    raw = getattr(dataset, "raw_dataset", dataset)
    rows = getattr(raw, "rows", None)
    if rows is None or len(rows) != len(dataset):
        return None
    if rows and isinstance(rows[0], dict):
        return [(row["id"], "speech_visual_qa", row["path"]) for row in rows]
    return rows


def cursor_eligible(dataset, train_cfg):
    if os.environ.get("MOVENS_SOURCE_CURSOR", "1") == "0":
        return False
    return (
        int(getattr(train_cfg, "stage", 0)) == 0
        and int(getattr(train_cfg, "source_accumulation_groups", 1)) == 1
        and (
            bool(getattr(train_cfg, "dynamic_source_refill", True))
            or int(getattr(train_cfg, "source_length_lookahead_batches", 1)) == 1
        )
        and (published_rows(dataset) is not None)
    )


class CommittedSourceCursor:
    def __init__(self, sampler, loader, rank, *, run=None):
        if sampler.optimizer_accumulation_groups != 1:
            raise ValueError("Committed cursor currently requires source accumulation=1")
        rows = published_rows(sampler.dataset)
        if rows is None:
            raise ValueError("Committed cursor requires the frozen published catalog")
        self.sampler, self.loader, self.rank = (sampler, loader, int(rank))
        if not 0 <= self.rank < sampler.world_size:
            raise ValueError("Invalid source cursor rank")
        self.ids = [str(r[0]) for r in rows]
        self.row_identity = hashlib.sha256(
            json.dumps(
                [(r[0], r[2], int(n)) for r, n in zip(rows, sampler.lengths)],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        self.run = Path(run) if run is not None else None
        self.epoch, self.completed = (int(sampler.epoch), 0)
        self.sampler.emit_epoch_indices = True
        self._configure_bootstrap()
        self._refresh_order()

    def _configure_bootstrap(self, *, completed=False):
        logical = int(self.sampler.batch_size)
        execution = int(getattr(self.sampler, "execution_batch_size", logical))
        full_pool_required = execution % logical != 0
        if full_pool_required and (
            not self.loader.dynamic_source_refill
            or execution * self.loader.length_lookahead_batches % logical
        ):
            raise ValueError("Execution batch/lookahead must form whole committed source batches")
        self.loader.bootstrap_completed = bool(completed) or full_pool_required

    def _refresh_order(self):
        self.order = self.sampler._ordered_indices(self.epoch)
        self.order_hash = hashlib.sha256(np.asarray(self.order, dtype="<i8").tobytes()).hexdigest()

    def enter_epoch(self, epoch):
        epoch = int(epoch)
        if epoch != self.epoch:
            self.epoch, self.completed = (epoch, 0)
            self.sampler.set_epoch(epoch)
            self.sampler.completed_groups = 0
            self._configure_bootstrap()
            self._refresh_order()

    def _protocol(self):
        s = self.sampler
        result = dict(
            format=FORMAT,
            seed=s.seed,
            epoch=self.epoch,
            world_size=s.world_size,
            batch_size=s.batch_size,
            accumulation_groups=s.optimizer_accumulation_groups,
            dataset_size=len(s.dataset),
            usable_size=s.usable_size,
            lookahead=self.loader.length_lookahead_batches,
            dynamic_refill=self.loader.dynamic_source_refill,
            source_identity_sha256=self.row_identity,
            order_sha256=self.order_hash,
            input_rng="explicit_epoch_index_cpu_rng_v1",
        )
        if getattr(s, "defer_max_steps", 0):
            result.update(
                deferred_max_steps=s.defer_max_steps,
                resume_prefix_epoch=s.resume_prefix_epoch,
                resume_prefix_sources=s.resume_prefix_sources,
            )
        return result

    def state_dict(self, *, complete=True):
        return dict(
            self._protocol(),
            completed_microgroups=self.completed,
            next_global_source_offset=self.completed * self.sampler.group_size,
            bootstrap_completed=bool(self.completed),
            complete=bool(complete),
        )

    def restore(self, saved):
        if not isinstance(saved, dict) or saved.get("format") != FORMAT:
            raise ValueError("Missing/unsupported committed source cursor")
        epoch = saved.get("epoch")
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("Invalid saved source epoch")
        self.epoch = epoch
        self.sampler.set_epoch(epoch)
        self._refresh_order()
        if any((saved.get(k) != v for k, v in self._protocol().items())):
            raise ValueError("Source order/data/seed/world/batch/loader contract changed")
        count = saved.get("completed_microgroups")
        if (
            not isinstance(count, int)
            or isinstance(count, bool)
            or count < 0
            or (count * self.sampler.group_size > self.sampler.usable_size)
            or (saved.get("next_global_source_offset") != count * self.sampler.group_size)
            or (saved.get("bootstrap_completed") is not bool(count))
            or (saved.get("complete") is not True)
        ):
            raise ValueError("Incomplete or invalid committed source boundary")
        self.completed = count
        self.sampler.completed_groups = count
        self._configure_bootstrap(completed=bool(count))

    def validate_batch(self, source_ids, global_step):
        count = len(source_ids)
        if count <= 0 or count % self.sampler.batch_size:
            raise ValueError("A source pool must contain whole rank-local batches")
        start = self.completed * self.sampler.group_size
        end = start + count * self.sampler.world_size
        expected = [
            self.ids[i] for i in self.order[start + self.rank : end : self.sampler.world_size]
        ]
        if collections.Counter(map(str, source_ids)) != collections.Counter(expected):
            raise RuntimeError("Fetched source IDs diverged from the committed sampler position")
        if self.run is not None:
            from movens_live.checkpoint_mirror import atomic_json

            atomic_json(
                self.run / "source_cursor" / f"rank{self.rank}.active.json",
                dict(
                    rank=self.rank,
                    global_step=int(global_step),
                    next_global_source_offset=start,
                    source_ids=list(map(str, source_ids)),
                    order_sha256=self.order_hash,
                ),
            )

    def commit(self, source_ids, global_step):
        count = len(source_ids)
        if count <= 0 or count % self.sampler.batch_size:
            raise ValueError("A completed pool must contain whole rank-local source batches")
        start = self.completed * self.sampler.group_size
        end = start + count * self.sampler.world_size
        expected = [
            self.ids[i] for i in self.order[start + self.rank : end : self.sampler.world_size]
        ]
        if collections.Counter(map(str, source_ids)) != collections.Counter(expected):
            raise RuntimeError("Consumed source IDs diverged from the committed sampler position")
        self.completed += count // self.sampler.batch_size
        self.loader.bootstrap_completed = True
        if self.run is not None:
            from movens_live.checkpoint_mirror import atomic_json

            directory = self.run / "source_cursor"
            directory.mkdir(exist_ok=True)
            record = dict(
                self.state_dict(),
                rank=self.rank,
                global_step=int(global_step),
                source_ids=list(map(str, source_ids)),
            )
            atomic_json(directory / f"rank{self.rank}.json", record)
            with (directory / f"rank{self.rank}.jsonl").open("a") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def restore_checkpoint_cursor(trainer, marker, checkpoint):
    cursor = getattr(trainer, "_source_cursor", None)
    saved = marker.get("stage0_data_cursor")
    if cursor is None:
        if saved:
            raise RuntimeError("Cannot ignore a saved cursor with an unsupported source loader")
        return False
    migration = None
    if saved is None:
        path = os.environ.get("MOVENS_SOURCE_CURSOR_MIGRATION")
        if not path:
            raise RuntimeError(
                "Legacy checkpoint has no source cursor. An audited, checkpoint-bound MOVENS_SOURCE_CURSOR_MIGRATION is required; refusing to replay the epoch prefix."
            )
        migration = json.loads(Path(path).read_text())
        checkpoint = Path(checkpoint)
        ready = json.loads((checkpoint / "checkpoint_complete.json").read_text())
        if (
            migration.get("mode") != "audited_coverage_repair"
            or migration.get("run") != str(Path(trainer.project_dir).resolve())
            or migration.get("checkpoint") != str(checkpoint.resolve())
            or (migration.get("checkpoint_version") != ready["version"])
            or (migration.get("checkpoint_step") != marker["global_step"])
        ):
            raise RuntimeError("Source cursor migration is not bound to this exact checkpoint")
        saved = migration["cursor"]
    cursor.restore(saved)
    exhausted = len(cursor.sampler) == 0
    if (
        getattr(cursor.sampler, "execution_batch_size", cursor.sampler.batch_size)
        != cursor.sampler.batch_size
    ):
        cursor._configure_bootstrap()
    trainer._source_resume_epoch = cursor.epoch + int(exhausted)
    trainer._source_cursor_migration = migration is not None
    if cursor.run is not None:
        from movens_live.checkpoint_mirror import atomic_json

        directory = cursor.run / "source_cursor"
        directory.mkdir(exist_ok=True)
        start = cursor.completed * cursor.sampler.group_size
        atomic_json(
            directory / f"rank{cursor.rank}.restore.json",
            dict(
                cursor.state_dict(),
                rank=cursor.rank,
                checkpoint_step=int(marker["global_step"]),
                audited_coverage_repair=migration is not None,
                next_source_ids=[
                    cursor.ids[i]
                    for i in cursor.order[
                        start + cursor.rank : start
                        + cursor.loader.length_lookahead_batches
                        * cursor.sampler.group_size : cursor.sampler.world_size
                    ]
                ],
            ),
        )
    return True
