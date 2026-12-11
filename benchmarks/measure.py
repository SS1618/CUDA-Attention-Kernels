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

def check_correctness(q, k, v, candidate_sdpa_a, candidate_sdpa_b=None):
    # Ground truth in FP64 via the MATH backend.
    with sdpa_kernel(SDPBackend.MATH):
        ref_fp64 = F.scaled_dot_product_attention(
            q.double(), k.double(), v.double()
        ).to(q.dtype)

    # Evaluate Candidate A against the FP64 reference.
    out_a = candidate_sdpa_a(q, k, v)
    assert (
        ref_fp64.shape == out_a.shape
    ), f"Candidate A shape mismatch: {ref_fp64.shape} vs {out_a.shape}"

    nan_mismatch_a = (torch.isnan(out_a) ^ torch.isnan(ref_fp64)).sum().item()
    inf_mismatch_a = (torch.isinf(out_a) ^ torch.isinf(ref_fp64)).sum().item()
    max_err_a = (out_a - ref_fp64).abs().max().item()

    # Dtype-aware tolerances
    if q.dtype == torch.float16:
        atol, rtol, err_floor = 1e-2, 1e-2, 1e-3
    elif q.dtype == torch.bfloat16:
        atol, rtol, err_floor = 2e-2, 1e-2, 5e-3
    else:  # float32 / float64
        atol, rtol, err_floor = 1e-4, 1e-4, 1e-5

    close_a = torch.isclose(ref_fp64, out_a, rtol=rtol, atol=atol)
    mismatch_count_a = (~close_a).sum().item()
    element_count = ref_fp64.numel()

    result = {
        "max_err_a": max_err_a,
        "mismatch_count_a": mismatch_count_a,
        "element_count": element_count,
        "mismatch_percent_a": 100.0 * mismatch_count_a / element_count,
        "nan_mismatch_a": nan_mismatch_a,
        "inf_mismatch_a": inf_mismatch_a,
    }

    # Without a second candidate, check A against the tolerance directly.
    if candidate_sdpa_b is None:
        passed = (
            nan_mismatch_a == 0 and inf_mismatch_a == 0 and mismatch_count_a == 0
        )
        result["correct"] = passed
    else:
        out_b = candidate_sdpa_b(q, k, v)
        assert (
            ref_fp64.shape == out_b.shape
        ), f"Candidate B shape mismatch: {ref_fp64.shape} vs {out_b.shape}"

        nan_mismatch_b = (torch.isnan(out_b) ^ torch.isnan(ref_fp64)).sum().item()
        inf_mismatch_b = (torch.isinf(out_b) ^ torch.isinf(ref_fp64)).sum().item()
        max_err_b = (out_b - ref_fp64).abs().max().item()

        passed = (
            nan_mismatch_a == 0
            and inf_mismatch_a == 0
            and max_err_a <= max(max_err_b * 2.0, err_floor)
        )
        result.update(
            {
                "correct": passed,
                "max_err_b": max_err_b,
                "nan_mismatch_b": nan_mismatch_b,
                "inf_mismatch_b": inf_mismatch_b,
            }
        )

    return result