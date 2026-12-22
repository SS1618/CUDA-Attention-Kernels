import argparse
import csv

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


def print_readable_results(results, variant_name=None, compare_all=False):
    title = "SDPA latency results"
    if compare_all:
        title += " - all variants"
    elif variant_name is not None:
        title += f" - {variant_name}"
    print(title)

    for index, result in enumerate(results, start=1):
        config = (
            f"B={result['batch_size']}  H={result['num_heads']}  "
            f"S={result['seq_len']}  D={result['head_dim']}  "
            f"dtype={str(result['dtype']).replace('torch.', '')}"
        )
        print(f"\nTest {index}: {config}")
        if "variant_name" in result:
            print(f"  Variant: {result['variant_name']}")
        status = result.get("status", "ok")
        print(f"  Status: {status.upper()}")
        if status == "ok":
            print(
                f"  Latency: mean {result['mean_ms']:.4f} ms; "
                f"median {result['median_ms']:.4f} ms; "
                f"min {result['min_ms']:.4f} ms; "
                f"max {result['max_ms']:.4f} ms"
            )
        elif result.get("error"):
            print(f"  Error: {result['error']}")

    completed = sum(result.get("status") == "ok" for result in results)
    unsupported = sum(result.get("status") == "unsupported" for result in results)
    variant_count = (
        len({result["variant_name"] for result in results})
        if compare_all
        else 1
    )
    print(
        f"\nSummary: {completed} completed, {unsupported} unsupported "
        f"({len(results)} total) across {variant_count} variant(s)"
    )


def write_csv_results(results, output_path):
    fieldnames = list(dict.fromkeys(key for result in results for key in result))
    if "variant_name" in fieldnames:
        fieldnames.remove("variant_name")
        fieldnames.insert(0, "variant_name")
    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = dict(result)
            row["dtype"] = str(row["dtype"]).replace("torch.", "")
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Sweep latency for registered SDPA variants"
    )
    parser.add_argument(
        "--csv",
        metavar="CSV_FILE",
        help="Write results as CSV to this file instead of a readable report",
    )
    parser.add_argument(
        "variant_name",
        nargs="?",
        choices=sorted(SDPA_REGISTRY.keys()),
        help="Registered SDPA variant to benchmark (omit with --compare-all)",
    )
    parser.add_argument(
        "--compare-all",
        action="store_true",
        help="Benchmark every registered SDPA variant",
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
    if args.compare_all and args.variant_name is not None:
        parser.error("variant_name cannot be used with --compare-all")
    if not args.compare_all and args.variant_name is None:
        parser.error("variant_name is required unless --compare-all is used")

    def measure_latency(candidate, query, key, value):
        try:
            result = measure_gpu_latency(
                query,
                key,
                value,
                candidate,
                num_warmup=args.warmup,
                num_iters=args.iterations,
            )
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

    variant_names = (
        sorted(SDPA_REGISTRY) if args.compare_all else [args.variant_name]
    )
    results = []
    for variant_name in variant_names:
        candidate_sdpa = create_sdpa_variant(variant_name)
        variant_results = sweep_sdpa_variant(
            candidate_sdpa,
            measure_latency,
            args.seq_lens,
            args.batch_sizes,
            args.head_dims,
            args.dtypes,
            args.num_heads,
        )
        if args.compare_all:
            for result in variant_results:
                result["variant_name"] = variant_name
        results.extend(variant_results)

    if args.csv:
        write_csv_results(results, args.csv)
    else:
        print_readable_results(
            results,
            variant_name=None if args.compare_all else args.variant_name,
            compare_all=args.compare_all,
        )


if __name__ == "__main__":
    main()
