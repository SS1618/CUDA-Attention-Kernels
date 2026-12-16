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


def print_readable_results(results, variant_name=None):
    title = "SDPA correctness results"
    if variant_name is not None:
        title += f" - {variant_name}"
    print(title)

    for index, result in enumerate(results, start=1):
        config = (
            f"B={result['batch_size']}  H={result['num_heads']}  "
            f"S={result['seq_len']}  D={result['head_dim']}  "
            f"dtype={str(result['dtype']).replace('torch.', '')}"
        )
        print(f"\nTest {index}: {config}")

        if "variant_a" in result and "variant_b" in result:
            print(f"  Comparing: {result['variant_a']} vs {result['variant_b']}")

        if result.get("correct") is not None:
            print(f"  Result: {'PASS' if result['correct'] else 'FAIL'}")
        else:
            print(f"  Status: {result.get('status', 'unknown').upper()}")

        for candidate in ("a", "b"):
            max_error_key = f"max_err_{candidate}"
            mismatch_key = f"mismatch_count_{candidate}"
            if max_error_key not in result and mismatch_key not in result:
                continue

            metrics = []
            if max_error_key in result:
                metrics.append(f"max abs error: {result[max_error_key]:.6g}")
            if mismatch_key in result:
                count = result[mismatch_key]
                total = result.get("element_count", 0)
                percent = result.get(f"mismatch_percent_{candidate}", 0.0)
                metrics.append(f"outside tolerance: {count:,}/{total:,} ({percent:.4f}%)")
            print(f"  Candidate {candidate.upper()}: " + "; ".join(metrics))

            nan_count = result.get(f"nan_mismatch_{candidate}")
            inf_count = result.get(f"inf_mismatch_{candidate}")
            if nan_count is not None or inf_count is not None:
                print(
                    f"    NaN mismatches: {nan_count or 0}; "
                    f"Inf mismatches: {inf_count or 0}"
                )

        if result.get("error"):
            print(f"  Error: {result['error']}")

    passed = sum(result.get("correct") is True for result in results)
    failed = sum(result.get("correct") is False for result in results)
    unsupported = sum(result.get("status") == "unsupported" for result in results)
    print(
        f"\nSummary: {passed} passed, {failed} failed, "
        f"{unsupported} unsupported ({len(results)} total)"
    )


def write_csv_results(results):
    fieldnames = list(dict.fromkeys(key for result in results for key in result))
    writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
    writer.writeheader()
    for result in results:
        row = dict(result)
        row["dtype"] = str(row["dtype"]).replace("torch.", "")
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Sweep correctness for a registered SDPA variant"
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Print results as CSV instead of a readable report",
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
        "--compare",
        nargs=2,
        metavar=("VARIANT_A", "VARIANT_B"),
        help="Compare two registered SDPA variants",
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

    if args.compare_all and args.compare is not None:
        parser.error("--compare cannot be used with --compare-all")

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
    elif args.compare is not None:
        if args.variant_name is not None:
            parser.error("variant_name cannot be used with --compare")
        unknown_names = [name for name in args.compare if name not in SDPA_REGISTRY]
        if unknown_names:
            parser.error(
                "unknown variant name(s): " + ", ".join(unknown_names)
            )

        name_a, name_b = args.compare
        candidate_a = create_sdpa_variant(name_a)
        candidate_b = create_sdpa_variant(name_b)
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
            parser.error(
                "variant_name is required unless --compare or --compare-all is used"
            )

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

    if args.csv:
        write_csv_results(results)
    else:
        print_readable_results(
            results,
            variant_name=(
                None
                if args.compare_all or args.compare is not None
                else args.variant_name
            ),
        )


if __name__ == "__main__":
    main()
