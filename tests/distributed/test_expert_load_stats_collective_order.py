# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.config.expert_load import ExpertLoadStatsConfig
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.v1.worker.expert_load_stats import ExpertLoadStats, ExpertLoadStatsGroup


def _deferred_stats_reduce_worker(rank: int, init_method: str) -> None:
    world_size = 2
    dist.init_process_group(
        "nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    stats = None
    try:
        torch.accelerator.set_device_index(rank)
        device = torch.device(current_platform.device_type, rank)
        ep_group = GroupCoordinator(
            group_ranks=[list(range(world_size))],
            local_rank=rank,
            torch_distributed_backend="nccl",
            use_device_communicator=False,
            group_name="expert_load_stats_order_test",
        )
        stats = ExpertLoadStats(
            ExpertLoadStatsConfig(enabled=True, log_interval=1, window_size=2),
            [0],
            2,
            {"ep_rank": rank},
            device,
            slot_owners=[np.array([0, 1])],
            ep_group_size=world_size,
        )
        stats.ep_group = ep_group
        stats.active = True
        stats_group = ExpertLoadStatsGroup([stats])
        forward_marker = torch.tensor([rank + 1], device=device)

        if rank == 0:
            stats_group.begin_step(0)
            stats_group.finish_step(defer_report=True)
            dist.all_reduce(forward_marker, group=ep_group.device_group)
            stats_group.flush_pending_reports()
        else:
            dist.all_reduce(forward_marker, group=ep_group.device_group)
            stats_group.begin_step(1)
            stats_group.finish_step()

        assert forward_marker.item() == world_size + 1
    finally:
        if stats is not None:
            stats.close()
        dist.destroy_process_group()


@pytest.mark.distributed
@pytest.mark.skipif(
    not current_platform.is_cuda() or not dist.is_nccl_available(),
    reason="CUDA and NCCL required",
)
def test_deferred_stats_reduce_follows_paired_forward():
    port = get_open_port()
    init_method = f"tcp://127.0.0.1:{port}"
    mp.spawn(
        _deferred_stats_reduce_worker,
        args=(init_method,),
        nprocs=2,
        join=True,
    )
