import argparse
import csv
import sys

import torch

from benchmarks.measure import measure_gpu_latency
from benchmarks.sweep import sweep_sdpa_variant
from sdpa_lib.registry import SDPA_REGISTRY, create_sdpa_variant


def parse_int_values(value):
    try:
        values = [int(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("values must be comma-separated integers") from exc
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("values must be positive integers")
    return sorted(set(values))


def parse_dtypes(value):
    dtype_names = {
        "float16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float": torch.float32,
        "float64": torch.float64,
        "double": torch.float64,
    }
    names = [item.strip().lower() for item in value.split(",")]
    invalid_names = [name for name in names if name not in dtype_names]
    if not names or invalid_names:
        valid_names = ", ".join(sorted(dtype_names))
        raise argparse.ArgumentTypeError(f"unsupported dtype; choose from {valid_names}")
    return list(dict.fromkeys(dtype_names[name] for name in names))


def main():
    parser = argparse.ArgumentParser(
        description="Sweep latency for a registered SDPA variant"
    )
    parser.add_argument(
        "variant_name",
        choices=sorted(SDPA_REGISTRY.keys()),
        help="Registered SDPA variant to benchmark",
    )
    parser.add_argument(
        "--seq-lens",
        type=parse_int_values,
        default=parse_int_values("128,256,512,1024"),
        help="Comma-separated sequence lengths (default: 128,256,512,1024)",
    )
    parser.add_argument(
        "--batch-sizes",
        type=parse_int_values,
        default=parse_int_values("1,2,4"),
        help="Comma-separated batch sizes (default: 1,2,4)",
    )
    parser.add_argument(
        "--head-dims",
        type=parse_int_values,
        default=parse_int_values("64"),
        help="Comma-separated head dimensions (default: 64)",
    )
    parser.add_argument(
        "--dtypes",
        type=parse_dtypes,
        default=parse_dtypes("float32"),
        help="Comma-separated dtypes: float16, bfloat16, float32, float64 "
        "(default: float32)",
    )
    parser.add_argument(
        "--num-heads",
        type=int,
        default=8,
        help="Number of attention heads (default: 8)",
    )
    parser.add_argument("--warmup", type=int, default=10, help="Warm-up iterations")
    parser.add_argument(
        "--iterations", type=int, default=100, help="Measured iterations"
    )
    args = parser.parse_args()

    if args.num_heads <= 0:
        parser.error("--num-heads must be positive")
    if args.warmup < 0 or args.iterations <= 0:
        parser.error("--warmup must be non-negative and --iterations must be positive")

    candidate_sdpa = create_sdpa_variant(args.variant_name)

    def measure_latency(candidate, query, key, value):
        return measure_gpu_latency(
            query,
            key,
            value,
            candidate,
            num_warmup=args.warmup,
            num_iters=args.iterations,
        )

    results = sweep_sdpa_variant(
        candidate_sdpa,
        measure_latency,
        args.seq_lens,
        args.batch_sizes,
        args.head_dims,
        args.dtypes,
        args.num_heads,
    )

    fieldnames = list(dict.fromkeys(key for result in results for key in result))
    writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
    writer.writeheader()
    for result in results:
        row = dict(result)
        row["dtype"] = str(row["dtype"]).replace("torch.", "")
        writer.writerow(row)


if __name__ == "__main__":
    main()
