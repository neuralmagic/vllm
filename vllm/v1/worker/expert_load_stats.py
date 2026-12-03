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
    finish_expert_load_iteration,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import triton

logger = init_logger(__name__)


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
    """Persistent target counters with two bounded asynchronous export slots.

    Graphs only reference `counts` and `num_valid_tokens`, never export slots.
    The inference stream snapshots into an owned slot; the copy stream waits
    on its ready event. A slot is reusable only after both D2H and writing end.
    Slow writers drop trace samples, not summary counts or inference steps.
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
    ):
        self.config = config
        self.device = device
        self.active = False  # Activated only after compilation and startup warmup.
        self.recording_enabled = False
        self.step_pending = False
        self.step_dummy = False
        self.iteration = 0
        self.dropped = 0
        shape = (len(layers), num_experts)
        self.counts = torch.zeros(shape, dtype=torch.int64, device=device)
        self.summary = torch.zeros_like(self.counts)
        self.shared_counts = shared_counts or [None] * len(layers)
        self.num_valid_tokens = torch.zeros((), dtype=torch.int32, device=device)
        self.record_enabled = torch.zeros((), dtype=torch.bool, device=device)
        capacity = config.window_size if config.trace_output_dir else 0
        self.slots = [
            _ExportSlot(
                torch.empty((capacity + 1, *shape), dtype=torch.int64, device=device),
                torch.empty(
                    (capacity + 1, *shape),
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
        self._set_recording(
            self.config.trace_output_dir is not None
            or step % self.config.log_interval == 0
        )
        self.step_pending = True
        self.step_dummy = is_dummy

    def set_valid_tokens(self, num_tokens: int) -> None:
        if self.step_pending:
            self.num_valid_tokens.fill_(num_tokens)

    def finish_step(self, *, clear_shared: bool = False) -> None:
        if self.step_pending:
            if not self.step_dummy:
                for index, shared in enumerate(self.shared_counts):
                    if shared is not None:
                        self.counts[index, : shared.numel()].copy_(shared)
            if clear_shared:
                for shared in self.shared_counts:
                    if shared is not None:
                        shared.zero_()
            self.step_pending = False
            self.step_dummy = False
            self.end()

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
            destinations.append(self.slots[0].device[1])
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

    def end(self) -> None:
        self.num_valid_tokens.zero_()
        self.iteration += 1
        report = self.iteration % self.config.log_interval == 0
        trace = self.config.trace_output_dir is not None
        destination = None
        if trace:
            if (
                self.current is None
                or len(self.current.iterations) == self.config.window_size
            ):
                self.dropped += 1
            else:
                self.current.iterations.append(self.iteration)
                destination = self.current.device[len(self.current.iterations)]
        finish_expert_load_iteration[(triton.cdiv(self.counts.numel(), 256),)](
            self.counts,
            self.summary,
            destination,
            self.counts.numel(),
            destination is not None,
            256,
            LATEST=trace or report,
        )
        trace_full = (
            self.current is not None
            and self.config.trace_output_dir is not None
            and len(self.current.iterations) == self.config.window_size
        )
        if self.current is not None and (report or trace_full):
            self._flush(report)

    def _flush(self, report_summary: bool) -> None:
        slot = self.current
        assert slot is not None
        slot.device[0].copy_(self.summary)
        self.summary.zero_()
        slot.ready.record()
        size = len(slot.iterations) + 1
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(slot.ready)
            slot.host[:size].copy_(slot.device[:size], non_blocking=True)
            slot.copied.record()
        slot.future = self.executor.submit(
            self._write_slot, slot, self.iteration, self.dropped, report_summary
        )
        self.dropped = 0
        self.current = None

    def _write_slot(
        self, slot: _ExportSlot, step_end: int, dropped: int, report_summary: bool
    ) -> None:
        # Only the reporter thread waits. The inference thread never does.
        slot.copied.synchronize()
        records = self.reporter.consume(
            slot.host[0].numpy(),
            slot.host[1 : len(slot.iterations) + 1].numpy(),
            slot.iterations,
            step_end,
            dropped,
            report_summary,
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
        self.end()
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
                self._flush(False)
            for slot in self.slots:
                if slot.future is not None:
                    slot.future.result()
        finally:
            self.executor.shutdown(wait=True)
            self.closed = True
