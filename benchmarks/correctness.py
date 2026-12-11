import argparse
import csv
from itertools import combinations
import sys

import torch

from benchmarks.measure import check_correctness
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


def check_with_compatibility_handler(query, key, value, candidate_a, candidate_b=None):
    try:
        result = check_correctness(query, key, value, candidate_a, candidate_b)
    except RuntimeError as exc:
        message = str(exc)
        lower_message = message.lower()
        is_unsupported = (
            "no available kernel" in lower_message
            or (
                "expected scalar type" in lower_message
                and "found" in lower_message
            )
        )
        if not is_unsupported:
            raise
        return {"status": "unsupported", "error": message}

    result["status"] = "ok"
    result["error"] = ""
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Sweep correctness for a registered SDPA variant"
    )
    parser.add_argument(
        "variant_name",
        nargs="?",
        choices=sorted(SDPA_REGISTRY.keys()),
        help="Registered SDPA variant to check (omit when using --compare-all)",
    )
    parser.add_argument(
        "--compare-all",
        action="store_true",
        help="Compare every registered variant pair",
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
    args = parser.parse_args()

    if args.num_heads <= 0:
        parser.error("--num-heads must be positive")

    if args.compare_all:
        if args.variant_name is not None:
            parser.error("variant_name cannot be used with --compare-all")
        if len(SDPA_REGISTRY) < 2:
            parser.error("--compare-all requires at least two registered variants")

        variant_names = sorted(SDPA_REGISTRY)
        variant_pairs = [
            (name_a, create_sdpa_variant(name_a), name_b, create_sdpa_variant(name_b))
            for name_a, name_b in combinations(variant_names, 2)
        ]
        results = []
        for seq_len in args.seq_lens:
            for batch_size in args.batch_sizes:
                for head_dim in args.head_dims:
                    for dtype in args.dtypes:
                        query = torch.randn(
                            batch_size,
                            args.num_heads,
                            seq_len,
                            head_dim,
                            dtype=dtype,
                            device="cuda",
                        )
                        key = torch.randn_like(query)
                        value = torch.randn_like(query)
                        for name_a, candidate_a, name_b, candidate_b in variant_pairs:
                            result = {
                                "seq_len": seq_len,
                                "batch_size": batch_size,
                                "num_heads": args.num_heads,
                                "head_dim": head_dim,
                                "dtype": dtype,
                                "variant_a": name_a,
                                "variant_b": name_b,
                            }
                            result.update(
                                check_with_compatibility_handler(
                                    query, key, value, candidate_a, candidate_b
                                )
                            )
                            results.append(result)
                        torch.cuda.empty_cache()
    else:
        if args.variant_name is None:
            parser.error("variant_name is required unless --compare-all is used")

        candidate_sdpa = create_sdpa_variant(args.variant_name)

        def check_variant(candidate, query, key, value):
            return check_with_compatibility_handler(
                query, key, value, candidate
            )

        results = sweep_sdpa_variant(
            candidate_sdpa,
            check_variant,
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
