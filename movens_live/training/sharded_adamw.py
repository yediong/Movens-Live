import torch
import os
import json
from pathlib import Path
from torch.distributed.optim import ZeroRedundancyOptimizer


class ShardedAdamW(ZeroRedundancyOptimizer):
    def __init__(self, params, **kwargs):
        super().__init__(
            params,
            optimizer_class=torch.optim.AdamW,
            overlap_with_ddp=False,
            parameters_as_bucket_view=os.environ.get("MOVENS_ZERO1_BUCKET_VIEW", "1") == "1",
            **kwargs,
        )
        self.state = self.optim.state

    def refresh_parameter_devices(self):
        devices = {p.device for p in self._all_params}
        if len(devices) != 1:
            raise RuntimeError(
                "MOVENS ZeRO-1 expects all trainable parameters on one device per rank"
            )
        device = next(iter(devices))
        if device != self._default_device:
            previous = [id(p) for g in self.optim.param_groups for p in g["params"]]
            self._clear_cache()
            self._default_device = device
            expected = [id(p) for g in self._partition_parameters()[self.rank] for p in g["params"]]
            if previous != expected:
                raise RuntimeError("Device placement changed ZeRO parameter ownership")
            self._build_param_buckets()
            self._changed_gather_signature = None
            self._changed_gather_layouts = []
            self._changed_gather_buffers = {}
            self._changed_sync_buffers = {}

    def _sync_changed_allgather(self, changed):
        import torch.distributed as dist

        grouped = {}
        for owner, groups in enumerate(self._partition_parameters()):
            for group in groups:
                for parameter in group["params"]:
                    if parameter in changed:
                        key = (parameter.device, parameter.dtype)
                        grouped.setdefault(key, [[] for _ in range(self.world_size)])[owner].append(
                            parameter
                        )
        counts = {
            key: [sum((p.numel() for p in row)) for row in rows] for key, rows in grouped.items()
        }
        selected_bytes = sum(
            (sum(counts[key]) * torch.empty((), dtype=key[1]).element_size() for key in grouped)
        )
        padded_bytes = sum(
            (
                max(counts[key]) * self.world_size * torch.empty((), dtype=key[1]).element_size()
                for key in grouped
            )
        )
        if padded_bytes > 1.25 * selected_bytes:
            return False
        signature = tuple((p in changed for p in self._all_params))
        if signature != getattr(self, "_changed_gather_signature", None):
            buffers = getattr(self, "_changed_gather_buffers", {})
            layouts = []
            for key, rows in grouped.items():
                device, dtype = key
                width = max(counts[key])
                pair = buffers.get(key)
                if pair is None or pair[0].numel() < width:
                    pair = (
                        torch.empty(width, device=device, dtype=dtype),
                        torch.empty(width * self.world_size, device=device, dtype=dtype),
                    )
                    buffers[key] = pair
                send, receive = (pair[0][:width], pair[1][: width * self.world_size])
                owner_views = []
                for owner, params in enumerate(rows):
                    offset = owner * width
                    views = []
                    for parameter in params:
                        views.append(
                            receive[offset : offset + parameter.numel()].view_as(parameter)
                        )
                        offset += parameter.numel()
                    owner_views.append(views)
                send_views = []
                offset = 0
                for parameter in rows[self.rank]:
                    send_views.append(send[offset : offset + parameter.numel()].view_as(parameter))
                    offset += parameter.numel()
                layouts.append((send, receive, rows, owner_views, send_views))
            self._changed_gather_buffers = buffers
            self._changed_gather_layouts = layouts
            self._changed_gather_signature = signature
        transfers = []
        for send, receive, rows, owner_views, send_views in self._changed_gather_layouts:
            if send_views:
                torch._foreach_copy_(send_views, [p.data for p in rows[self.rank]])
            handle = dist.all_gather_into_tensor(
                receive, send, group=self.process_group, async_op=True
            )
            transfers.append((handle, rows, owner_views))
        for handle, rows, owner_views in transfers:
            handle.wait()
            for owner, params in enumerate(rows):
                if owner != self.rank and params:
                    torch._foreach_copy_([p.data for p in params], owner_views[owner])
        self.last_sync_stats.update(
            mode="changed_allgather",
            collective_payload_bytes=padded_bytes,
            padding_ratio=padded_bytes / max(1, selected_bytes),
        )
        return True

    def _sync_params(self):
        if os.environ.get("MOVENS_ZERO1_SKIP_UNCHANGED_BROADCAST", "0") != "1":
            return super()._sync_params()
        import torch.distributed as dist

        parameters = self._all_params
        owners = self._param_to_rank
        active = torch.tensor(
            [int(owners[p] == self.rank and p.grad is not None) for p in parameters],
            dtype=torch.int32,
            device=self._default_device,
        )
        dist.all_reduce(active, op=dist.ReduceOp.SUM, group=self.process_group)
        selected = active.cpu().tolist()
        changed = {p for p, flag in zip(parameters, selected) if flag}
        total_bytes = sum((p.numel() * p.element_size() for p in parameters))
        changed_bytes = sum((p.numel() * p.element_size() for p in changed))
        self.last_sync_stats = dict(
            full_parameter_bytes=total_bytes,
            selected_parameter_bytes=changed_bytes,
            activity_control_bytes=active.numel() * active.element_size(),
        )
        if changed_bytes >= 0.85 * total_bytes:
            self.last_sync_stats["mode"] = "full"
            self.last_sync_stats["selected_parameter_bytes"] = total_bytes
            return super()._sync_params()
        self.last_sync_stats["mode"] = "unchanged_parameters_skipped"
        if not changed:
            return
        if os.environ.get("MOVENS_ZERO1_SYNC_BACKEND", "broadcast") == "allgather":
            if self._sync_changed_allgather(changed):
                return
        buffers = getattr(self, "_changed_sync_buffers", {})
        self._changed_sync_buffers = buffers
        transfers = []
        for owner in range(self.world_size):
            groups = {}
            for group in self._partition_parameters()[owner]:
                for parameter in group["params"]:
                    if parameter in changed:
                        groups.setdefault((parameter.device, parameter.dtype), []).append(parameter)
            for (device, dtype), params in groups.items():
                count = sum((p.numel() for p in params))
                key = (owner, device, dtype)
                buffer = buffers.get(key)
                if buffer is None or buffer.numel() < count:
                    buffer = torch.empty(count, device=device, dtype=dtype)
                    buffers[key] = buffer
                buffer = buffer[:count]
                views = []
                offset = 0
                for parameter in params:
                    views.append(buffer[offset : offset + parameter.numel()].view_as(parameter))
                    offset += parameter.numel()
                if self.rank == owner:
                    torch._foreach_copy_(views, [p.data for p in params])
                source = dist.distributed_c10d.get_global_rank(self.process_group, owner)
                handle = dist.broadcast(buffer, src=source, group=self.process_group, async_op=True)
                transfers.append((handle, params, views, owner))
        for handle, params, views, owner in transfers:
            handle.wait()
            if self.rank != owner:
                torch._foreach_copy_([p.data for p in params], views)

    def load_state_dict(self, state_dict):
        self.refresh_parameter_devices()
        super().load_state_dict(state_dict)
        for group in self.optim.param_groups:
            if group.get("fused") or group.get("capturable"):
                for parameter in group["params"]:
                    state = self.optim.state.get(parameter, {})
                    if isinstance(state.get("step"), torch.Tensor):
                        state["step"] = state["step"].to(parameter.device)
        self.state = self.optim.state
        self._state_device_checked = False
        self._all_state_dicts = []
        report = os.environ.get("MOVENS_ZERO1_REPORT_DIR")
        if report and self.optim.state:
            root = Path(report)
            root.mkdir(parents=True, exist_ok=True)
            sizes = {
                name: sum(
                    (
                        value.numel() * value.element_size()
                        for state in self.optim.state.values()
                        for key, value in state.items()
                        if key == name and isinstance(value, torch.Tensor)
                    )
                )
                for name in ("exp_avg", "exp_avg_sq", "step")
            }
            record = dict(
                rank=self.rank,
                world_size=self.world_size,
                state_bytes=sum(sizes.values()),
                state_bytes_by_tensor=sizes,
                local_parameters=sum(
                    (p.numel() for g in self.optim.param_groups for p in g["params"])
                ),
                global_parameters=sum((p.numel() for g in self.param_groups for p in g["params"])),
                qa_updates=[
                    g.get("qa_updates")
                    for g in self.param_groups
                    if g.get("group_name") == "speech_qa"
                ],
                adam_steps=[
                    float(state["step"]) for state in self.optim.state.values() if "step" in state
                ],
            )
            (root / f"rank-{self.rank}-loaded.json").write_text(json.dumps(record))

    def prepare_file_checkpoint(self, directory):
        import torch.distributed as dist

        self.refresh_parameter_devices()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        local = {}
        for parameter, state in self.optim.state.items():
            index = self._param_to_index[parameter]
            local[index] = {
                key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                for key, value in state.items()
            }
        path = directory / f".zero1-state-rank{self.rank}.pt"
        torch.save(local, path)
        del local
        dist.barrier(group=self.process_group)
        if self.rank == 0:
            state = {}
            for rank in range(self.world_size):
                part = directory / f".zero1-state-rank{rank}.pt"
                shard = torch.load(part, map_location="cpu", weights_only=False)
                if state.keys() & shard.keys():
                    raise RuntimeError("Duplicate ZeRO state ownership")
                state.update(shard)
                part.unlink()
            groups = torch.optim.Optimizer.state_dict(self)["param_groups"]
            self._checkpoint_state = {"state": dict(sorted(state.items())), "param_groups": groups}
        dist.barrier(group=self.process_group)

    def state_dict(self):
        if getattr(self, "_checkpoint_state", None) is not None:
            result = self._checkpoint_state
            self._checkpoint_state = None
            return result
        if self._all_state_dicts:
            result = super().state_dict()
            self._all_state_dicts = []
            return result
        result = torch.optim.Optimizer.state_dict(self)
        if self.rank == 0 and result["state"]:
            raise RuntimeError("Consolidate all ZeRO ranks before saving optimizer.bin")
        result["state"] = {}
        return result

    def step(self, closure=None, **kwargs):
        self.refresh_parameter_devices()
        if not getattr(self, "_state_device_checked", False):
            for group in self.optim.param_groups:
                for parameter in group["params"]:
                    for key, value in list(self.optim.state.get(parameter, {}).items()):
                        if isinstance(value, torch.Tensor) and (
                            key != "step" or group.get("fused") or group.get("capturable")
                        ):
                            self.optim.state[parameter][key] = value.to(parameter.device)
            self.state = self.optim.state
            self._state_device_checked = True
        self._all_state_dicts = []
        result = super().step(closure=closure, **kwargs)
        report = os.environ.get("MOVENS_ZERO1_SYNC_REPORT_DIR")
        stats = getattr(self, "last_sync_stats", None)
        if report and stats:
            count = getattr(self, "_sync_observed_steps", 0) + 1
            self._sync_observed_steps = count
            self._sync_selected_sum = (
                getattr(self, "_sync_selected_sum", 0) + stats["selected_parameter_bytes"]
            )
            if count in (1, 20) or count % 200 == 0:
                root = Path(report)
                root.mkdir(parents=True, exist_ok=True)
                record = dict(
                    rank=self.rank,
                    optimizer_steps=count,
                    last=stats,
                    average_parameter_bytes=self._sync_selected_sum / count,
                    full_parameter_bytes=stats["full_parameter_bytes"],
                    extra_buffer_bytes=sum(
                        (
                            t.numel() * t.element_size()
                            for t in getattr(self, "_changed_sync_buffers", {}).values()
                        )
                    )
                    + sum(
                        (
                            t.numel() * t.element_size()
                            for pair in getattr(self, "_changed_gather_buffers", {}).values()
                            for t in pair
                        )
                    ),
                )
                target = root / f"rank-{self.rank}.json"
                temp = target.with_suffix(".tmp")
                temp.write_text(json.dumps(record))
                temp.replace(target)
        return result


def local_adam(optimizer):
    optimizer = getattr(optimizer, "optimizer", optimizer)
    return optimizer.optim if isinstance(optimizer, ShardedAdamW) else optimizer


def consolidate_for_checkpoint(optimizer, directory):
    optimizer = getattr(optimizer, "optimizer", optimizer)
    if isinstance(optimizer, ShardedAdamW):
        optimizer.prepare_file_checkpoint(directory)
