# Baseline MoE Dispatch
import time
import torch
import torch.distributed as dist
import torch.nn as nn
import logging
import os
from dataclasses import dataclass
from typing import Any, Callable
from torch.multiprocessing import spawn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ProcessGroupInfo:
    world_size: int
    world_local_size: int
    rank: int
    node_rank: int
    local_rank: int
    device: torch.device

def worker_launch(
    local_rank: int,
    world_size: int,
    world_local_size: int,
    node_rank: int,
    init_method: str,
    worker_fn: Callable,
    *args: Any,
    **kwargs: Any
) -> None:
    rank = node_rank * world_local_size + local_rank
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    
    # Initialize process group with both CPU and CUDA backends
    torch.distributed.init_process_group(
        backend="cpu:gloo,cuda:nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )

    try:
        pgi = ProcessGroupInfo(
            world_size=world_size,
            world_local_size=world_local_size,
            rank=rank,
            node_rank=node_rank,
            local_rank=local_rank,
            device=device,
        )
        worker_fn(pgi, *args, **kwargs)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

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
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.experts_per_token = experts_per_token
        self.max_num_tokens = max_num_tokens
        self.rank = rank
        self.world_size = world_size
        self.dp_size = dp_size
        self.num_local_experts = num_experts // world_size

    def forward(self, x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor):
        batch_size, seq_len, _ = x.shape
        num_tokens = batch_size * seq_len
        device = x.device

        if self.rank == 0:
            logger.info("\nTesting dispatch:")
            logger.info(f"Input shape: {x.shape}")
            logger.info(f"First token input: {x[0,0,:5].tolist()}")
            logger.info(f"First few indices: {indices[:5].tolist()}")

        # Convert to float16 for efficiency
        x = x.to(torch.float16)
        x = x.view(-1, self.hidden_dim)  # [num_tokens, hidden_dim]

        # Initialize output tensors
        num_local_experts = self.num_experts // self.world_size
        expert_outputs = torch.zeros(
            (num_local_experts, self.max_num_tokens * self.dp_size, self.hidden_dim),
            dtype=torch.float16,
            device=device
        )
        expert_token_counts = torch.zeros(num_local_experts, dtype=torch.int32, device=device)

        # Process each token's expert assignments
        for token_idx in range(num_tokens):
            for expert_idx in range(self.experts_per_token):
                # Get expert assignment
                global_expert_idx = indices[token_idx, expert_idx].item()
                target_rank = global_expert_idx // num_local_experts
                local_expert_idx = global_expert_idx % num_local_experts

                # Skip if not for this rank
                if target_rank != self.rank:
                    continue

                # Get current position in expert's buffer
                pos = expert_token_counts[local_expert_idx].item()
                if pos < self.max_num_tokens * self.dp_size:
                    # Copy token data to expert buffer
                    expert_outputs[local_expert_idx, pos] = x[token_idx]
                    expert_token_counts[local_expert_idx] += 1

        # Prepare chunks for all-to-all
        chunks = []
        for r in range(self.world_size):
            chunk = expert_outputs if r == self.rank else torch.zeros_like(expert_outputs)
            chunks.append(chunk)

        # All-to-all communication
        output_chunks = [torch.zeros_like(chunks[0]) for _ in range(self.world_size)]
        dist.all_to_all(output_chunks, chunks)

        # Combine received chunks
        final_output = output_chunks[self.rank]

        if self.rank == 0:
            logger.info(f"\nAfter dispatch:")
            logger.info(f"Tokens per local expert: {expert_token_counts.tolist()}")
            logger.info(f"Output shape: {final_output.shape}")
            logger.info(f"First expert first 5 tokens:")
            for i in range(min(5, expert_token_counts[0])):
                logger.info(f"Token {i}: {final_output[0,i,:5].tolist()}")

            # Debug: Print non-zero elements
            non_zero = torch.nonzero(final_output.abs().sum(dim=-1))
            logger.info(f"Number of non-zero token positions: {len(non_zero)}")
            if len(non_zero) > 0:
                logger.info(f"First few non-zero positions: {non_zero[:5].tolist()}")

        return final_output


def worker_function(pgi: ProcessGroupInfo, *args: Any, **kwargs: Any):
    try:
        rank = pgi.rank
        local_rank = pgi.local_rank
        world_size = pgi.world_size
        device = pgi.device

        # Model parameters
        hidden_dim = 512
        num_experts = 8
        experts_per_token = 2
        max_num_tokens = 1024
        dp_size = 2
        batch_size = 4
        seq_len = 32

        model = MoELayer(
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            experts_per_token=experts_per_token,
            max_num_tokens=max_num_tokens,
            rank=rank,
            world_size=world_size,
            dp_size=dp_size,
        ).to(device)

        # Generate sample input
        torch.manual_seed(42 + rank)
        x = torch.randn(batch_size, seq_len, hidden_dim, dtype=torch.float16, device=device)
        indices = torch.randint(0, num_experts, (batch_size * seq_len, experts_per_token), device=device)
        weights = torch.rand(batch_size * seq_len, experts_per_token, dtype=torch.float32, device=device)
        weights = weights / weights.sum(dim=-1, keepdim=True)

        # Warmup
        logger.info(f"Rank {rank}: Starting warmup")
        for _ in range(10):
            with torch.no_grad():
                _ = model(x, indices, weights)
        
        torch.cuda.synchronize()
        dist.barrier()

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

        if rank == 0:
            # Save baseline results
            torch.save({
                'output': output.cpu(),
                'latency': avg_time,
                'x': x.cpu(),
                'indices': indices.cpu(),
                'weights': weights.cpu(),
                'avg_latency_across_ranks': avg_across_ranks,
                'all_ranks_latency': [t.item() for t in times]
            }, 'baseline_output.pt')

    except Exception as e:
        logger.error(f"Error on rank {rank}: {e}", exc_info=True)
        raise e

def parallel_launch(world_size: int, worker_fn: Callable, *args: Any, **kwargs: Any) -> None:
    spawn(
        worker_launch,
        args=(
            world_size,
            world_size,
            0,
            "tcp://localhost:29500",
            worker_fn,
        ) + args,
        nprocs=world_size,
        join=True,
    )

def main():
    world_size = torch.cuda.device_count()
    logger.info(f"Starting with {world_size} GPUs")
    parallel_launch(world_size, worker_function)

if __name__ == "__main__":
    main()
