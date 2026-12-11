import argparse

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from triton.testing import do_bench
from sdpa_lib.registry import SDPA_REGISTRY, create_sdpa_variant


def measure_gpu_latency(q, k, v, candidate_sdpa, num_warmup=10, num_iters=100):
    """Measure CUDA kernel latency statistics in milliseconds."""
    for _ in range(num_warmup):
        _ = candidate_sdpa(q, k, v)

    torch.cuda.synchronize()

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_iters)]

    for i in range(num_iters):
        start_events[i].record()
        _ = candidate_sdpa(q, k, v)
        end_events[i].record()

    torch.cuda.synchronize()
    deltas = [start_events[i].elapsed_time(end_events[i]) for i in range(num_iters)]
    deltas.sort()
    return {
        "mean_ms": sum(deltas) / num_iters,
        "median_ms": deltas[num_iters // 2],
        "min_ms": deltas[0],
        "max_ms": deltas[-1],
    }

def measure_gpu_latency_triton(q, k, v, candidate_sdpa, num_warmup=10, num_iters=100):
    ms, min_ms, max_ms = do_bench(lambda: candidate_sdpa(q, k, v), warmup=num_warmup, rep=num_iters)
    return {
        "median_ms": ms,
        "min_ms": min_ms,
        "max_ms": max_ms,
    }

def check_correctness(q, k, v, candidate_sdpa):
    reference_output = F.scaled_dot_product_attention(q, k, v)
    candidate_output = candidate_sdpa(q, k, v)

    assert reference_output.shape == candidate_output.shape, f"shape mismatch {reference_output.shape} vs {candidate_output.shape}"
    nan_mismatch = torch.isnan(candidate_output) ^ torch.isnan(reference_output)
    inf_mismatch = torch.isinf(candidate_output) ^ torch.isinf(reference_output)
    close = torch.isclose(reference_output, candidate_output, rtol=1e-4, atol=1e-4)
    mismatch_count = (~close).sum().item()
    element_count = reference_output.numel()
    return {
        "correct": mismatch_count == 0,
        "mismatch_count": mismatch_count,
        "element_count": element_count,
        "mismatch_percent": 100 * mismatch_count / element_count,
        "nan_mismatch_count": nan_mismatch.sum().item(),
        "inf_mismatch_count": inf_mismatch.sum().item(),
    }