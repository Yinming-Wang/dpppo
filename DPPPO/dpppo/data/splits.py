from __future__ import annotations

import math
import random
from typing import Dict, List, Mapping


def split_indices(num_items: int, ratios: Mapping[str, float], seed: int) -> Dict[str, List[int]]:
    if num_items < 0:
        raise ValueError("num_items must be non-negative")
    if not ratios:
        raise ValueError("ratios must contain at least one split")
    total = sum(ratios.values())
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError(f"split ratios must sum to 1.0, got {total}")
    if any(value < 0 for value in ratios.values()):
        raise ValueError("split ratios must be non-negative")

    rng = random.Random(seed)
    shuffled = list(range(num_items))
    rng.shuffle(shuffled)

    exact_sizes = {name: num_items * ratio for name, ratio in ratios.items()}
    sizes = {name: int(math.floor(size)) for name, size in exact_sizes.items()}
    remainder = num_items - sum(sizes.values())
    by_fraction = sorted(
        ratios.keys(),
        key=lambda name: (exact_sizes[name] - sizes[name], name),
        reverse=True,
    )
    for name in by_fraction[:remainder]:
        sizes[name] += 1

    result: Dict[str, List[int]] = {}
    offset = 0
    for name in ratios:
        size = sizes[name]
        result[name] = shuffled[offset : offset + size]
        offset += size
    return result


def select_dataset_splits(dataset, ratios: Mapping[str, float], seed: int):
    indices = split_indices(len(dataset), ratios, seed)
    return {name: dataset.select(split_indices_) for name, split_indices_ in indices.items()}


def select_fraction(dataset, fraction: float, seed: int):
    if fraction <= 0 or fraction > 1:
        raise ValueError("fraction must be in (0, 1]")
    if fraction == 1:
        return dataset
    count = max(1, int(len(dataset) * fraction))
    shuffled_indices = split_indices(len(dataset), {"selected": fraction, "unused": 1 - fraction}, seed)
    return dataset.select(shuffled_indices["selected"][:count])
