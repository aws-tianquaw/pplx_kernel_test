# Custom multi-node

import time
import torch
import torch.distributed as dist
import torch.nn as nn
import logging
import os
from dataclasses import dataclass
from typing import Any, Callable
from torch.multiprocessing import spawn

from pplx_kernels import nvshmem_init
from pplx_kernels.all_to_all import AllToAll
from cuda.core.experimental import Device

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ProcessGroupInfo:
    world_size: int
    world_local_size: int
    rank: int
    node_rank: int
    local_rank: int
    is_multi_node: bool
    device: torch.device


class MoELayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_experts: int,
        experts_per_token: int,
        max_num_tokens: int,
        rank: int,
        world_size: int,
        dp_size: int,
        is_multi_node: bool
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.experts_per_token = experts_per_token
        self.max_num_tokens = max_num_tokens
        self.rank = rank
        self.world_size = world_size
        self.dp_size = dp_size
        self.is_multi_node = is_multi_node
        self.block_size = 64  # Block size for memory alignment

        logger.info(f"Rank {rank}: Creating AllToAll")
        
        # Calculate hidden_dim_scale_bytes properly
        hidden_dim_scale_bytes = (
            0 
            if torch.float16.itemsize != 1
            else (
                (hidden_dim + self.block_size - 1) 
                // self.block_size 
                * torch.float32.itemsize
            )
        )
        
        # Initialize AllToAll
        if self.is_multi_node:
          self.all_to_all = AllToAll.internode(
            max_num_tokens=max_num_tokens,
            num_experts=num_experts,
            experts_per_token=experts_per_token,
            rank=rank,
            world_size=world_size,
            dp_size=dp_size,
            hidden_dim=hidden_dim,
            hidden_dim_bytes=hidden_dim * torch.float16.itemsize,
            hidden_dim_scale_bytes=hidden_dim_scale_bytes,
        )
        else:
          self.all_to_all = AllToAll.intranode(
              max_num_tokens=max_num_tokens,
              num_experts=num_experts,
              experts_per_token=experts_per_token,
              rank=rank,
              world_size=world_size,
              dp_size=dp_size,
              hidden_dim=hidden_dim,
              hidden_dim_bytes=hidden_dim * torch.float16.itemsize,
              hidden_dim_scale_bytes=0,
              group_name="default"
          )

        logger.info(f"Rank {rank}: AllToAll created")

        # Expert networks
        num_local_experts = num_experts // world_size
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, 2048, dtype=torch.float32),  # intermediate_size from config
                nn.GELU(),
                nn.Linear(2048, hidden_dim, dtype=torch.float32)
            ) for _ in range(num_local_experts)
        ])

        # Calculate expert assignment (for logging comparison)
        self.expert_start_idx = rank * num_local_experts
        self.expert_end_idx = (rank + 1) * num_local_experts
        logger.info(f"Rank {rank}: Local experts from {self.expert_start_idx} to {self.expert_end_idx-1}")

    def forward(self, x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor):
      try:
          logger.info(f"Rank {self.rank}: Starting forward pass")
          batch_size, seq_len, _ = x.shape
          num_tokens = batch_size * seq_len
          device = x.device

          logger.info(f"Rank {self.rank}: Input shape={x.shape}, num_tokens={num_tokens}")

          # Convert input to appropriate dtypes
          logger.info(f"Rank {self.rank}: Converting input dtypes")
          x = x.to(torch.float16)
          weights = weights.to(torch.float32)

          # Prepare tensors for dispatch
          logger.info(f"Rank {self.rank}: Preparing tensors for dispatch")
          num_local_experts = self.num_experts // self.world_size
          logger.info(f"Rank {self.rank}: num_local_experts={num_local_experts}")

          expert_num_tokens = torch.empty(
              num_local_experts,
              dtype=torch.int32,
              device=device
          )
          expert_x = torch.empty(
              (num_local_experts, self.max_num_tokens * self.dp_size, self.hidden_dim),
              dtype=torch.float16,
              device=device
          )
          bound_m = torch.tensor([num_tokens], dtype=torch.uint32, device=device)

          logger.info(f"Rank {self.rank}: Created tensors - expert_x shape={expert_x.shape}")
          logger.info(f"Rank {self.rank}: indices shape={indices.shape}, max_index={indices.max()}")
          logger.info(f"Rank {self.rank}: weights shape={weights.shape}, sum={weights.sum()}")

          # Dispatch tokens to experts
          logger.info(f"Rank {self.rank}: Starting dispatch")
          try:
              self.all_to_all.dispatch(
                  out_expert_num_tokens=expert_num_tokens,
                  out_expert_x=expert_x,
                  out_expert_x_scale=None,
                  dp_x=x.view(-1, self.hidden_dim),
                  dp_x_scale=None,
                  indices=indices.to(torch.uint32),
                  bound_m=bound_m
              )
              logger.info(f"Rank {self.rank}: Dispatch completed successfully")
          except Exception as e:
              logger.error(f"Rank {self.rank}: Error during dispatch: {str(e)}")
              raise

          logger.info(f"Rank {self.rank}: After dispatch - expert_num_tokens={expert_num_tokens.tolist()}")
          
          # Process tokens with experts
          logger.info(f"Rank {self.rank}: Starting expert processing")
          expert_y = torch.zeros_like(expert_x)
          for i in range(num_local_experts):
              logger.info(f"Rank {self.rank}: Processing expert {i}/{num_local_experts}")
              if expert_num_tokens[i] > 0:
                  logger.info(f"Rank {self.rank}: Expert {i} has {expert_num_tokens[i]} tokens")
                  expert_input = expert_x[i, :expert_num_tokens[i]].to(torch.float32)
                  expert_output = self.experts[i](expert_input)
                  expert_y[i, :expert_num_tokens[i]] = expert_output.to(torch.float16)

          logger.info(f"Rank {self.rank}: Expert processing completed")

          # Combine expert outputs
          logger.info(f"Rank {self.rank}: Starting combine")
          y = torch.full(
              (num_tokens, self.hidden_dim),
              torch.nan,
              dtype=torch.float16,
              device=device
          )

          try:
              self.all_to_all.combine(
                  out_tokens=y,
                  indices=indices.to(torch.uint32),
                  weights=weights,
                  expert_y=expert_y,
                  bound_m=bound_m
              )
              logger.info(f"Rank {self.rank}: Combine completed successfully")
          except Exception as e:
              logger.error(f"Rank {self.rank}: Error during combine: {str(e)}")
              raise

          torch.cuda.synchronize()
          logger.info(f"Rank {self.rank}: CUDA synchronized")

          if not torch.isnan(y).any():
              logger.info(f"Rank {self.rank}: Output is valid (no NaNs)")
          else:
              logger.warning(f"Rank {self.rank}: Output contains NaNs!")

          logger.info(f"Rank {self.rank}: Forward pass completed successfully")
          return y.view(batch_size, seq_len, self.hidden_dim)

      except Exception as e:
          logger.error(f"Rank {self.rank}: Fatal error in forward pass: {str(e)}", exc_info=True)
          raise

def worker_function(pgi: ProcessGroupInfo, *args: Any, **kwargs: Any) -> None:
    try:
        rank = pgi.rank
        local_rank = pgi.local_rank
        world_size = pgi.world_size
        device = pgi.device

        logger.info(f"Process {rank}/{world_size} (local_rank: {local_rank}) initialized")

        # Model parameters from the config
        hidden_dim = 1024  # hidden_size from config
        num_experts = 64   # num_experts from config
        experts_per_token = 4  # expert_top_k from config
        batch_size = 4   # global_batch from config
        seq_len = 8     # sequence_len from config
        
        # Calculate max_num_tokens
        max_num_tokens = 20
        dp_size = 4  # keeping this the same as it's related to implementation

        # Create model with updated parameters
        model = MoELayer(
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            experts_per_token=experts_per_token,
            max_num_tokens=max_num_tokens,
            rank=rank,
            world_size=world_size,
            dp_size=dp_size,
            is_multi_node=pgi.is_multi_node,
        ).to(device)

        # Create tensors that will be broadcast
        x = torch.empty(batch_size, seq_len, hidden_dim, dtype=torch.float16, device=device)
        indices = torch.empty(batch_size * seq_len, experts_per_token, dtype=torch.long, device=device)
        weights = torch.empty(batch_size * seq_len, experts_per_token, dtype=torch.float32, device=device)

        # Broadcast the tensors to all ranks
        dist.broadcast(x, 0)
        dist.broadcast(indices, 0)
        dist.broadcast(weights, 0)

        # Broadcast model parameters
        with torch.no_grad():
            for param in model.parameters():
                dist.broadcast(param, 0)

        logger.info(f"Rank {rank}: Initialized with same state as baseline")

        # Generate sample input
        torch.manual_seed(42 + rank)  # Same seed as baseline
        x = torch.randn(batch_size, seq_len, hidden_dim, dtype=torch.float16, device=device)
        indices = torch.randint(
            0, num_experts,
            (batch_size * seq_len, experts_per_token),
            device=device
        )
        weights = torch.rand(
            batch_size * seq_len, experts_per_token,
            dtype=torch.float32,
            device=device
        )
        weights = weights / weights.sum(dim=-1, keepdim=True)

        # Warmup
        logger.info(f"Rank {rank}: Starting warmup")
        for _ in range(10):
            with torch.no_grad():
                _ = model(x, indices, weights)
        
        torch.cuda.synchronize()
        dist.barrier()  # Ensure all ranks finished warmup
        logger.info(f"Rank {rank}: Warmup completed")

        # Benchmark
        num_iters = 3
        start_time = time.time()
        
        with torch.no_grad():
            for i in range(num_iters):
                output = model(x, indices, weights)
                torch.cuda.synchronize()
                if rank == 0 and i % 20 == 0:
                    logger.info(f"Completed iteration {i}/{num_iters}")

        end_time = time.time()
        avg_time = (end_time - start_time) / num_iters * 1000  # ms

        # Gather timing statistics from all ranks
        times = [torch.zeros_like(torch.tensor(avg_time)) for _ in range(world_size)]
        dist.all_gather(times, torch.tensor(avg_time))
        
        if rank == 0:
            avg_across_ranks = sum(t.item() for t in times) / world_size
            logger.info(f"\nLatency statistics:")
            logger.info(f"Average across ranks: {avg_across_ranks:.2f} ms")
            for i, t in enumerate(times):
                logger.info(f"Rank {i}: {t.item():.2f} ms")

        logger.info(f"Rank {rank}: Forward pass completed")
        logger.info(f"Rank {rank}: Output shape: {output.shape}")
        logger.info(f"Rank {rank}: Output dtype: {output.dtype}")
        logger.info(f"Rank {rank}: Average latency: {avg_time:.2f} ms")

        # Save output for comparison (rank 0 only)
        if rank == 0:
            torch.save({
                'output': output.cpu(),
                'latency': avg_time,
                'x': x.cpu(),
                'indices': indices.cpu(),
                'weights': weights.cpu(),
                'avg_latency_across_ranks': avg_across_ranks,
                'all_ranks_latency': [t.item() for t in times]
            }, 'custom_output.pt')

    except Exception as e:
        logger.error(f"Error on rank {rank}: {e}", exc_info=True)
        raise e

def worker_launch_single_node(
    local_rank: int,
    world_size: int,
    world_local_size: int,
    node_rank: int,
    init_method: str,
    worker_fn: Callable,
    *args: Any,
    **kwargs: Any
) -> None:
    # Calculate global rank
    rank = node_rank * world_local_size + local_rank
    
    # Set CUDA device
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    
    # Initialize process group with both CPU and CUDA backends
    torch.distributed.init_process_group(
        backend="cpu:gloo,cuda:nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    
    # Get and register the default process group
    world_group = torch.distributed.group.WORLD
    assert world_group is not None
    torch._C._distributed_c10d._register_process_group("default", world_group)

    # Synchronize all processes
    barrier = torch.tensor([rank], device=device)
    torch.distributed.all_reduce(barrier)

    try:
        # Create ProcessGroupInfo
        pgi = ProcessGroupInfo(
            world_size=world_size,
            world_local_size=world_local_size,
            rank=rank,
            node_rank=node_rank,
            local_rank=local_rank,
            is_multi_node=False,
            device=device,
        )
        
        # Call worker function
        worker_fn(pgi, *args, **kwargs)
        
    except Exception as e:
        logger.error(f"Error in worker process {rank}: {e}", exc_info=True)
        raise
    finally:
        # Cleanup
        if dist.is_initialized():
            dist.destroy_process_group()

def worker_launch_multi_node(
    local_rank: int,
    world_size: int,
    world_local_size: int,
    node_rank: int,
    init_method: str,
    worker_fn: Callable,
    *args: Any,
    **kwargs: Any
) -> None:
    # Calculate global rank
    rank = node_rank * world_local_size + local_rank
    
    # Set CUDA device
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    
    # Initialize process group
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )

    # Initialize NVSHMEM
    dev = Device(local_rank)
    dev.set_current()
    nvshmem_init(
        global_rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=dev
    )

    try:
        # Create ProcessGroupInfo
        pgi = ProcessGroupInfo(
            world_size=world_size,
            world_local_size=world_local_size,
            rank=rank,
            node_rank=node_rank,
            local_rank=local_rank,
            is_multi_node=True,
            device=device,
        )
        
        # Call worker function
        worker_fn(pgi, *args, **kwargs)
        
    except Exception as e:
        logger.error(f"Error in worker process {rank}: {e}", exc_info=True)
        raise
    finally:
        # Cleanup
        nvshmem.finalize()
        if dist.is_initialized():
            dist.destroy_process_group()

def parallel_launch_from_env(
    worker_fn: Callable,
    *args: Any,
    **kwargs: Any
) -> None:
    """
    Launch worker function across multiple nodes using environment variables.
    """
    # Get environment variables
    world_size = int(os.environ["WORLD_SIZE"])
    world_local_size = int(os.environ["WORLD_LOCAL_SIZE"])
    node_rank = int(os.environ["NODE_RANK"])
    master_addr = os.environ["MASTER_ADDR"]
    master_port = os.environ["MASTER_PORT"]

    init_method = f"tcp://{master_addr}:{master_port}"

    # Launch processes on this node
    spawn(
        worker_launch_multi_node,
        args=(
            world_size,
            world_local_size,
            node_rank,
            "env://",
            worker_fn,
        ) + args,
        nprocs=world_local_size,
        join=True,
    )

def parallel_launch(world_size: int, worker_fn: Callable, *args: Any, **kwargs: Any) -> None:
    """Launch multiple processes for parallel execution."""
    spawn(
        worker_launch_single_node,
        args=(
            world_size,  # world_size
            world_size,  # world_local_size
            0,          # node_rank
            "tcp://localhost:29500",  # init_method
            worker_fn,
        ) + args,
        nprocs=world_size,
        join=True,
    )

def main():
    if "WORLD_SIZE" in os.environ:
        # Multi-node launch
        parallel_launch_from_env(worker_function)
    else:
        # Single-node launch
        world_size = torch.cuda.device_count()
        logger.info(f"Starting with {world_size} GPUs")
        
        parallel_launch(world_size, worker_function)

if __name__ == "__main__":
    main()
