import torch


def sweep_sdpa_variant(
    candidate_sdpa,
    measurement_fn,
    seq_lengths,
    batch_sizes,
    head_dims,
    dtypes,
    num_heads,
):
    results = []
    for seq_len in seq_lengths:
        for batch_size in batch_sizes:
            for head_dim in head_dims:
                for dtype in dtypes:
                    query = torch.randn(
                        batch_size, num_heads, seq_len, head_dim,
                        dtype=dtype, device="cuda",
                    )
                    key = torch.randn_like(query)
                    value = torch.randn_like(query)
                    measurement = measurement_fn(candidate_sdpa, query, key, value)
                    if not isinstance(measurement, dict):
                        raise TypeError("measurement_fn must return a dictionary")

                    result = {
                        "seq_len": seq_len,
                        "batch_size": batch_size,
                        "num_heads": num_heads,
                        "head_dim": head_dim,
                        "dtype": dtype,
                    }
                    overlapping_keys = result.keys() & measurement.keys()
                    if overlapping_keys:
                        names = ", ".join(sorted(overlapping_keys))
                        raise ValueError(
                            f"measurement result keys conflict with sweep fields: {names}"
                        )
                    result.update(measurement)
                    results.append(result)
                    torch.cuda.empty_cache()
    return results