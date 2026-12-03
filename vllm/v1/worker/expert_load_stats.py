# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.config.expert_load import (
    ExpertLoadStatsConfig,
    resolve_expert_load_stats_mode,
)
from vllm.distributed import get_ep_group, get_pp_group, get_tp_group
from vllm.distributed.expert_load import (
    ExpertLoadLayer,
    copy_expert_load_trace_window,
    finish_expert_load_iteration,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import triton

logger = init_logger(__name__)


def _trace_window_steps(step: int, window_size: int) -> list[int]:
    return list(range(max(1, step - window_size + 1), step + 1))


@dataclass(frozen=True)
class _ExpertLoadReportPlan:
    report_summary: bool
    trace_steps: tuple[int, ...]
    drop_trace: bool


def _make_report_plan(
    step: int, config: ExpertLoadStatsConfig, trace_slot_available: bool
) -> _ExpertLoadReportPlan | None:
    if step % config.log_interval:
        return None
    trace_steps = tuple(
        _trace_window_steps(step, config.window_size) if config.trace_output_dir else ()
    )
    return _ExpertLoadReportPlan(
        report_summary=True,
        trace_steps=trace_steps,
        drop_trace=bool(trace_steps) and not trace_slot_available,
    )


def _advance_trace_window(pending_steps: set[int], plan: _ExpertLoadReportPlan) -> int:
    if not plan.trace_steps:
        return 0
    expired = {step for step in pending_steps if step < plan.trace_steps[0]}
    pending_steps.difference_update(expired)
    if plan.drop_trace:
        pending_steps.update(plan.trace_steps)
    else:
        pending_steps.difference_update(plan.trace_steps)
    return len(expired)


def _step_is_eligible(step: int, config: ExpertLoadStatsConfig) -> bool:
    return config.trace_output_dir is not None or step % config.log_interval == 0


def _requires_sample(
    step: int, config: ExpertLoadStatsConfig, recording_enabled: bool
) -> bool:
    return recording_enabled or _step_is_eligible(step, config)


class ExpertLoadReporter:
    """CPU-only JSONL writer, called serially after an export event completes."""

    def __init__(
        self,
        config: ExpertLoadStatsConfig,
        layers: list[int],
        num_experts: int,
        ranks: dict[str, int],
        expert_counts: list[int] | None = None,
    ):
        self.config = config
        self.layers = layers
        self.expert_counts = expert_counts or [num_experts] * len(layers)
        self.labels = {
            "model_role": "target",
            "expert_identity": "physical",
            **ranks,
        }
        self.counts = np.zeros((len(layers), num_experts), dtype=np.int64)
        self.dropped = 0
        self.export_errors = 0
        self.path: Path | None = None
        if config.trace_output_dir:
            rank_suffix = "-".join(f"{key}{value}" for key, value in ranks.items())
            self.path = Path(config.trace_output_dir) / (
                f"expert-load-{rank_suffix}-{uuid4().hex}.jsonl"
            )

    def consume(
        self,
        summary: np.ndarray,
        traces: np.ndarray,
        iterations: list[int],
        step_end: int,
        dropped: int,
        report_summary: bool,
    ) -> list[dict[str, Any]]:
        self.dropped += dropped
        records = []
        for iteration, trace in zip(iterations, traces):
            for index, (layer, counts) in enumerate(zip(self.layers, trace)):
                counts = counts[: self.expert_counts[index]]
                records.append(
                    {
                        "event": "vllm.expert_load.iteration",
                        **self.labels,
                        "iteration": iteration,
                        "forward_index": 0,
                        "layer": layer,
                        "counts": counts.tolist(),
                    }
                )
        if report_summary:
            self.counts[:] = summary
            for index, (layer, counts) in enumerate(zip(self.layers, self.counts)):
                counts = counts[: self.expert_counts[index]]
                total = int(counts.sum())
                mean = total / len(counts)
                record = {
                    "event": "vllm.expert_load",
                    **self.labels,
                    "layer": layer,
                    "step_begin": step_end,
                    "step_end": step_end,
                    "assignments": total,
                    "max": int(counts.max()),
                    "mean": mean,
                    "max_mean_ratio": float(counts.max() / mean) if total else 0.0,
                    "unused_experts": int(np.count_nonzero(counts == 0)),
                    "dropped_trace_iterations": self.dropped,
                }
                record["counts"] = counts.tolist()
                records.append(record)
            self.counts.fill(0)
            self.dropped = 0
        return records

    def write(self, records: list[dict[str, Any]]) -> None:
        if self.path is not None and not self.export_errors:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as output:
                    for record in records:
                        output.write(json.dumps(record, separators=(",", ":")) + "\n")
            except OSError:
                self.export_errors += 1
                logger.exception(
                    "Expert-load JSONL export disabled after a write error; "
                    "serving and summary logging will continue."
                )
        summaries = [r for r in records if r["event"] == "vllm.expert_load"]
        if summaries:
            logger.info(
                "Expert-load steps %d-%d: %d layers, %d assignments, "
                "max layer max/mean %.3f, %d dropped trace iterations, "
                "%d export errors.",
                summaries[0]["step_begin"],
                summaries[0]["step_end"],
                len(summaries),
                sum(r["assignments"] for r in summaries),
                max(r["max_mean_ratio"] for r in summaries),
                summaries[0]["dropped_trace_iterations"],
                self.export_errors,
            )


@dataclass
class _ExportSlot:
    device: torch.Tensor
    host: torch.Tensor
    ready: torch.cuda.Event
    copied: torch.cuda.Event
    future: Future | None = None
    iterations: list[int] = field(default_factory=list)


class ExpertLoadStats:
    """Persistent target counters with rolling history and async export slots.

    Graphs only reference `counts` and `num_valid_tokens`. Trace windows use
    a rolling device buffer; report snapshots are copied asynchronously.
    """

    @classmethod
    def create(
        cls, vllm_config: VllmConfig, model: torch.nn.Module, device: torch.device
    ) -> ExpertLoadStats | None:
        stats_config = vllm_config.expert_load_stats_config
        if stats_config is not None and not stats_config.enabled:
            return None
        legacy = vllm_config.parallel_config.eplb_config
        mode = resolve_expert_load_stats_mode(stats_config, legacy.log_balancedness)
        if mode == "disabled":
            return None
        unsupported_reason = cls.validate(vllm_config)
        if unsupported_reason is not None:
            if mode == "explicit":
                raise ValueError(unsupported_reason)
            logger.warning_once(
                "Legacy expert balancedness reporting is unsupported here and will "
                "be skipped: %s",
                unsupported_reason,
            )
            return None
        config = stats_config or ExpertLoadStatsConfig(
            enabled=True, log_interval=legacy.log_balancedness_interval
        )
        from vllm.model_executor.layers.fused_moe.layer import MoERunner
        from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
            RoutedExpertsCaptureSource,
        )
        from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter

        modules = []
        for module in model.modules():
            if isinstance(module, RoutedExpertsCaptureSource):
                reason = "Expert-load stats do not support custom MoE routers"
                if mode == "explicit":
                    raise ValueError(reason)
                logger.warning_once(
                    "Legacy expert balancedness reporting is unsupported here and "
                    "will be skipped: %s",
                    reason,
                )
                return None
            if not isinstance(module, MoERunner):
                continue
            if module._quant_method.is_monolithic or not isinstance(
                module.router, BaseRouter
            ):
                reason = (
                    "Expert-load stats require a non-monolithic BaseRouter MoE backend"
                )
                if mode == "explicit":
                    raise ValueError(reason)
                logger.warning_once(
                    "Legacy expert balancedness reporting is unsupported here and "
                    "will be skipped: %s",
                    reason,
                )
                return None
            if module.moe_config.sp_size not in (
                1,
                vllm_config.parallel_config.tensor_parallel_size,
            ):
                reason = "Unsupported expert-load sequence-parallel topology"
                if mode == "explicit":
                    raise ValueError(reason)
                logger.warning_once(
                    "Legacy expert balancedness reporting is unsupported here and "
                    "will be skipped: %s",
                    reason,
                )
                return None
            modules.append(module)
        layers = [module.layer_id for module in modules]
        if len(layers) != len(set(layers)):
            raise ValueError("Expert-load stats require unique target MoE layer IDs")
        if not modules:
            if mode == "explicit":
                raise ValueError("Expert-load stats require a MoE target model")
            logger.warning_once(
                "Legacy expert balancedness reporting requires a MoE target model; "
                "reporting will be skipped."
            )
            return None
        if mode == "legacy" and vllm_config.parallel_config.enable_eplb:
            # EPLB still owns the compatibility logger until its metrics are
            # moved to this reporter.
            return None
        tp_rank = get_tp_group().rank_in_group
        # Replicated routing belongs to TP rank zero. Avoid counters and empty
        # exports on replicas; SP routing before dispatch owns a local shard.
        modules = [
            module
            for module in modules
            if tp_rank == 0
            or (module.moe_config.sp_size > 1 and not module.do_naive_dispatch_combine)
        ]
        if not modules:
            return None
        layers = [module.layer_id for module in modules]

        shared_counts = [
            getattr(
                getattr(module.router, "eplb_state", None), "expert_load_view", None
            )
            for module in modules
        ]
        shared_load_buffer = None
        if any(shared is not None for shared in shared_counts):
            layer_states = [module.router.eplb_state for module in modules]
            shared_buffers = [
                getattr(layer_state, "expert_load_buffer", None)
                for layer_state in layer_states
            ]
            layer_indices = [
                getattr(layer_state, "moe_layer_idx", None)
                for layer_state in layer_states
            ]
            valid_layer_indices = [
                index for index in layer_indices if isinstance(index, int)
            ]
            shared_load_buffer = shared_buffers[0]
            if (
                any(shared is None for shared in shared_counts)
                or shared_load_buffer is None
                or any(buffer is not shared_load_buffer for buffer in shared_buffers)
                or len(valid_layer_indices) != len(modules)
                or sorted(valid_layer_indices) != list(range(len(modules)))
                or shared_load_buffer.ndim != 2
                or shared_load_buffer.dtype not in (torch.int32, torch.int64)
                or shared_load_buffer.shape[0] != len(modules)
                or any(
                    shared is None
                    or shared.numel() > shared_load_buffer.shape[1]
                    or shared.data_ptr() != shared_load_buffer[index].data_ptr()
                    for shared, index in zip(shared_counts, valid_layer_indices)
                )
            ):
                raise ValueError(
                    "Expert-load stats require one shared EPLB load buffer "
                    "covering every target MoE layer"
                )
            ordered = sorted(
                zip(valid_layer_indices, modules, shared_counts),
                key=lambda item: item[0],
            )
            modules = [module for _, module, _ in ordered]
            shared_counts = [shared for _, _, shared in ordered]
            layers = [module.layer_id for module in modules]

        physical_maps = []
        for module, shared in zip(modules, shared_counts):
            routed_experts = getattr(module, "routed_experts", None)
            global_to_physical = getattr(
                routed_experts,
                "expert_global_to_physical",
                getattr(module, "expert_global_to_physical", None),
            )
            if (
                getattr(module.router, "eplb_state", None) is not None
                and shared is None
            ):
                reason = "EPLB did not expose its physical load view"
                if mode == "explicit":
                    raise ValueError(f"Expert-load stats require {reason.lower()}")
                logger.warning_once(
                    "Legacy expert balancedness reporting is unsupported here and "
                    "will be skipped: %s",
                    reason,
                )
                return None
            if shared is not None:
                global_to_physical = None
            elif (
                global_to_physical is None
                and getattr(module, "expert_placement_strategy", "linear") != "linear"
            ):
                reason = "Cannot resolve the static physical expert map"
                if mode == "explicit":
                    raise ValueError(f"Expert-load stats {reason.lower()}")
                logger.warning_once(
                    "Legacy expert balancedness reporting is unsupported here and "
                    "will be skipped: %s",
                    reason,
                )
                return None
            physical_maps.append(global_to_physical)

        def physical_expert_count(module: Any) -> int:
            eplb_view = getattr(
                getattr(module.router, "eplb_state", None), "expert_load_view", None
            )
            if eplb_view is not None:
                return eplb_view.numel()
            global_to_physical = getattr(
                getattr(module, "routed_experts", None),
                "expert_global_to_physical",
                getattr(module, "expert_global_to_physical", None),
            )
            manager = getattr(
                getattr(module, "routed_experts", None), "expert_map_manager", None
            )
            global_count = getattr(
                manager, "global_num_experts", module.moe_config.num_logical_experts
            )
            return (
                global_to_physical.numel()
                if global_to_physical is not None
                else global_count
            )

        expert_counts = [physical_expert_count(module) for module in modules]
        if min(expert_counts) <= 0:
            raise ValueError("Expert-load stats require physical expert slots")
        ranks = {
            "dp_rank": vllm_config.parallel_config.data_parallel_rank,
            "tp_rank": tp_rank,
            "pp_rank": get_pp_group().rank_in_group,
            "ep_rank": get_ep_group().rank_in_group,
        }
        stats = cls(
            config,
            layers,
            max(expert_counts),
            ranks,
            device,
            expert_counts,
            shared_counts,
            shared_load_buffer,
        )
        for index, module in enumerate(modules):
            assert isinstance(module.router, BaseRouter)
            if shared_counts[index] is not None:
                continue
            module.router.expert_load_stats = ExpertLoadLayer(
                stats.counts[index, : expert_counts[index]],
                stats.num_valid_tokens,
                ranks["dp_rank"],
                ranks["tp_rank"],
                module.moe_config.sp_size,
                module.do_naive_dispatch_combine,
                physical_maps[index],
                stats.record_enabled,
            )
        return stats

    @staticmethod
    def validate(vllm_config: VllmConfig) -> str | None:
        parallel = vllm_config.parallel_config
        if not current_platform.is_cuda():
            return "Expert-load stats currently require CUDA"
        if (
            parallel.use_ubatching
            or parallel.enable_elastic_ep
            or parallel.prefill_context_parallel_size > 1
            or parallel.decode_context_parallel_size > 1
        ):
            return "Expert-load stats do not support ubatching, Elastic EP, or CP"
        if not parallel.enable_expert_parallel:
            return "Expert-load stats require expert parallelism"
        if get_ep_group().world_size <= 1:
            return "Expert-load stats require EP size greater than one"
        if parallel.all2all_backend in {"moonep", "passthrough"}:
            return (
                "Expert-load stats require an all2all backend that supports EPLB; "
                f"{parallel.all2all_backend!r} is unsupported"
            )
        if vllm_config.lora_config is not None:
            return "Expert-load stats do not support LoRA"
        if (
            vllm_config.ec_transfer_config is not None
            or vllm_config.cache_config.kv_sharing_fast_prefill
        ):
            return (
                "Expert-load stats do not support EC transfer or KV-sharing "
                "fast prefill"
            )
        if vllm_config.speculative_config is not None and getattr(
            vllm_config.speculative_config, "enable_adaptive_verification", False
        ):
            return "Expert-load stats do not support adaptive verification"
        return None

    def __init__(
        self,
        config: ExpertLoadStatsConfig,
        layers: list[int],
        num_experts: int,
        ranks: dict[str, int],
        device: torch.device,
        expert_counts: list[int] | None = None,
        shared_counts: list[torch.Tensor | None] | None = None,
        shared_load_buffer: torch.Tensor | None = None,
    ):
        self.config = config
        self.device = device
        self.active = False  # Activated only after compilation and startup warmup.
        self.recording_enabled = False
        self.step_pending = False
        self.step_dummy = False
        self.iteration = 0
        self.dropped = 0
        self.pending_trace_steps: set[int] = set()
        shape = (len(layers), num_experts)
        self.shared_load_buffer = shared_load_buffer
        self.counts = (
            shared_load_buffer
            if shared_load_buffer is not None
            else torch.zeros(shape, dtype=torch.int64, device=device)
        )
        self.summary = torch.zeros(shape, dtype=torch.int64, device=device)
        self.shared_counts = shared_counts or [None] * len(layers)
        self.num_valid_tokens = torch.zeros((), dtype=torch.int32, device=device)
        self.record_enabled = torch.zeros((), dtype=torch.bool, device=device)
        self.trace_history = (
            torch.zeros((config.window_size, *shape), dtype=torch.int64, device=device)
            if config.trace_output_dir
            else None
        )
        capacity = config.window_size if config.trace_output_dir else 0
        self.slots = [
            _ExportSlot(
                torch.empty((capacity, *shape), dtype=torch.int64, device=device),
                torch.empty(
                    (capacity, *shape),
                    dtype=torch.int64,
                    device="cpu",
                    pin_memory=True,
                ),
                torch.cuda.Event(),
                torch.cuda.Event(),
            )
            for _ in range(2)
        ]
        self.current: _ExportSlot | None = self.slots[0]
        self.copy_stream = torch.cuda.Stream(device=device)
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="expert-load"
        )
        self.reporter = ExpertLoadReporter(
            config, layers, num_experts, ranks, expert_counts
        )
        self.closed = False
        logger.info(
            "Expert-load stats enabled for %d target layers; physical slots, "
            "local token ownership, draft forwards excluded. "
            "Buffer bytes: %d GPU, %d pinned CPU.",
            len(layers),
            self.counts.nbytes
            + self.summary.nbytes
            + (self.trace_history.nbytes if self.trace_history is not None else 0)
            + sum(slot.device.nbytes for slot in self.slots),
            sum(slot.host.nbytes for slot in self.slots),
        )

    def _acquire(self) -> None:
        if self.current is not None:
            return
        for slot in self.slots:
            if slot.future is None or slot.future.done():
                if slot.future is not None:
                    slot.future.result()  # I/O errors are handled by the reporter.
                    slot.future = None
                slot.iterations = []
                self.current = slot
                return

    def begin(self, num_tokens: int) -> None:
        self._acquire()
        self.num_valid_tokens.fill_(num_tokens)

    def _set_recording(self, enabled: bool) -> None:
        if enabled != self.recording_enabled:
            self.record_enabled.fill_(enabled)
            self.recording_enabled = enabled

    def begin_step(self, num_tokens: int, *, is_dummy: bool = False) -> None:
        if not self.active or self.step_pending:
            return
        self.begin(num_tokens)
        step = self.iteration + 1
        self._set_recording(self._step_is_eligible(step))
        self.step_pending = True
        self.step_dummy = is_dummy

    def _step_is_eligible(self, step: int) -> bool:
        return _step_is_eligible(step, self.config)

    def _needs_sample(self, step: int) -> bool:
        return _requires_sample(step, self.config, self.recording_enabled)

    def set_valid_tokens(self, num_tokens: int) -> None:
        if self.step_pending:
            self.num_valid_tokens.fill_(num_tokens)

    def finish_step(self, *, clear_shared: bool = False) -> None:
        if self.step_pending:
            needs_sample = self._needs_sample(self.iteration + 1)
            if self.shared_load_buffer is None and not self.step_dummy and needs_sample:
                for index, shared in enumerate(self.shared_counts):
                    if shared is not None:
                        self.counts[index, : shared.numel()].copy_(shared)
            elif self.shared_load_buffer is not None and self.step_dummy:
                self.shared_load_buffer.zero_()
            if clear_shared and self.shared_load_buffer is None:
                for shared in self.shared_counts:
                    if shared is not None:
                        shared.zero_()
            self.step_pending = False
            self.step_dummy = False
            self.end(clear_shared=clear_shared)

    def abort_step(self) -> None:
        if not self.step_pending:
            return
        self.step_pending = False
        self.num_valid_tokens.zero_()
        self.record_enabled.zero_()
        self.recording_enabled = False
        self.counts.zero_()
        for shared in self.shared_counts:
            if shared is not None:
                shared.zero_()

    def warmup(self) -> None:
        """Compile export kernels before the serving-time JIT guard is enabled."""
        self.num_valid_tokens.zero_()
        self.counts.zero_()
        self.summary.zero_()
        destinations = [None]
        if self.config.trace_output_dir:
            assert self.trace_history is not None
            self.trace_history.zero_()
            destinations.append(self.trace_history[0])
        for destination in destinations:
            finish_expert_load_iteration[(triton.cdiv(self.counts.numel(), 256),)](
                self.counts,
                self.summary,
                destination,
                self.counts.numel(),
                destination is not None,
                256,
                LATEST=self.config.trace_output_dir is not None,
            )
        if self.trace_history is not None:
            copy_expert_load_trace_window[(triton.cdiv(self.counts.numel(), 256),)](
                self.trace_history,
                self.slots[0].device[0],
                1,
                0,
                self.counts.numel(),
                self.config.window_size,
                256,
            )

    def end(self, *, clear_shared: bool = False) -> None:
        self.iteration += 1
        step = self.iteration
        report = step % self.config.log_interval == 0
        trace = self.config.trace_output_dir is not None
        if not self._needs_sample(step):
            if clear_shared:
                if self.shared_load_buffer is not None:
                    self.shared_load_buffer.zero_()
                else:
                    self.counts.zero_()
                    for shared in self.shared_counts:
                        if shared is not None:
                            shared.zero_()
            return

        trace_destination = None
        if trace:
            assert self.trace_history is not None
            trace_destination = self.trace_history[(step - 1) % self.config.window_size]
        finish_expert_load_iteration[(triton.cdiv(self.counts.numel(), 256),)](
            self.counts,
            self.summary,
            trace_destination,
            self.counts.numel(),
            trace,
            256,
            LATEST=report or trace,
            CLEAR_COUNTS=self.shared_load_buffer is None or clear_shared,
        )
        self.num_valid_tokens.zero_()

        if report:
            if trace:
                self._acquire()
            plan = _make_report_plan(
                step, self.config, trace_slot_available=self.current is not None
            )
            assert plan is not None
            self.dropped += _advance_trace_window(self.pending_trace_steps, plan)
            if plan.trace_steps and not plan.drop_trace:
                slot = self.current
                assert slot is not None
                slot.iterations = list(plan.trace_steps)
                assert self.trace_history is not None
                start_row = (plan.trace_steps[0] - 1) % self.config.window_size
                num_values = self.counts.numel()
                copy_expert_load_trace_window[
                    (triton.cdiv(len(plan.trace_steps) * num_values, 256),)
                ](
                    self.trace_history,
                    slot.device,
                    len(plan.trace_steps),
                    start_row,
                    num_values,
                    self.config.window_size,
                    256,
                )
            dropped = self.dropped
            if plan.report_summary:
                self._queue_summary(step, dropped)
            if plan.trace_steps and not plan.drop_trace:
                self._flush(step)
            self.dropped = 0

    def _queue_summary(self, step_end: int, dropped: int) -> None:
        snapshot = torch.empty_like(self.summary)
        snapshot.copy_(self.summary)
        self.summary.zero_()
        host = torch.empty(
            self.summary.shape,
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
        ready = torch.cuda.Event()
        ready.record()
        copied = torch.cuda.Event()
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(ready)
            host.copy_(snapshot, non_blocking=True)
            copied.record()
        self.executor.submit(
            self._write_summary, host, snapshot, copied, step_end, dropped
        )

    def _write_summary(
        self,
        host: torch.Tensor,
        snapshot: torch.Tensor,
        copied: torch.cuda.Event,
        step_end: int,
        dropped: int,
    ) -> None:
        copied.synchronize()
        del snapshot
        records = self.reporter.consume(
            host.numpy(),
            np.empty((0, *host.shape), dtype=np.int64),
            [],
            step_end,
            dropped,
            True,
        )
        self.reporter.write(records)

    def _flush(self, step_end: int) -> None:
        slot = self.current
        assert slot is not None
        slot.ready.record()
        size = len(slot.iterations)
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(slot.ready)
            slot.host[:size].copy_(slot.device[:size], non_blocking=True)
            slot.copied.record()
        slot.future = self.executor.submit(self._write_slot, slot, step_end)
        self.current = None

    def _write_slot(self, slot: _ExportSlot, step_end: int) -> None:
        # Only the reporter thread waits. The inference thread never does.
        slot.copied.synchronize()
        records = self.reporter.consume(
            np.empty((0, *slot.host.shape[1:]), dtype=np.int64),
            slot.host[: len(slot.iterations)].numpy(),
            slot.iterations,
            step_end,
            0,
            False,
        )
        self.reporter.write(records)

    @contextmanager
    def record(self, num_tokens: int) -> Iterator[None]:
        """Bound collection to a real target forward, outside graph capture."""
        if not self.active or num_tokens == 0:
            yield
            return
        self.begin(num_tokens)
        self._set_recording(True)
        try:
            yield
        except BaseException:
            self.num_valid_tokens.zero_()
            self.counts.zero_()
            self._set_recording(False)
            raise
        self.end(clear_shared=self.shared_load_buffer is not None)
        self._set_recording(False)

    @torch.inference_mode()
    def close(self) -> None:
        if self.closed:
            return
        self.active = False
        try:
            # Shutdown is allowed to wait; serving never waits on the writer.
            for slot in self.slots:
                if slot.future is not None:
                    slot.future.result()
            self._acquire()
            if self.current is not None and self.current.iterations:
                self._flush(self.iteration)
            for slot in self.slots:
                if slot.future is not None:
                    slot.future.result()
        finally:
            self.executor.shutdown(wait=True)
            self.closed = True
