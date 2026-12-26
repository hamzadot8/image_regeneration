"""Validated settings for a run."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


class InputError(ValueError):
    """A file or setting the user can correct. The message is shown as is."""


# What the window, the command line and memory warnings call each setting.
LABELS = {
    "generations": "Generations",
    "block_count": "Block count",
    "resolution": "Working resolution",
    "min_block_px": "Smallest block",
    "max_block_fraction": "Largest block",
    "colors_from_target": "Start with target colors",
    "islands": "Islands",
    "population": "Island population",
    "migration_interval": "Migration interval",
    "mutated_genes": "Mutation rate",
    "seed": "Seed",
}


@dataclass(frozen=True)
class Settings:
    """Everything that shapes a picture apart from the images themselves."""

    block_count: int = 2000
    resolution: int = 640
    min_block_px: float = 3.0
    max_block_fraction: float = 0.12
    colors_from_target: bool = True
    islands: int = 6
    population: int = 4  # of each island
    generations: int = 160_000
    migration_interval: int = 1000  # generations
    mutated_genes: int = 1
    seed: int = 0

    def __post_init__(self) -> None:
        """Raise InputError for a value that cannot give a picture."""
        for name, limit in unmet_limits(vars(self)).items():
            raise InputError(f"{LABELS[name]} must be {limit}, got {getattr(self, name)}.")


def unmet_limits(values: Mapping[str, Any]) -> dict[str, str]:
    """Return what each value that cannot give a picture must be instead, by name.

    `values` has every setting.
    """
    blocks, largest = values["block_count"], values["max_block_fraction"]
    largest_px = largest * values["resolution"]
    limits = {
        "block_count": (1 <= blocks <= 100_000, "from 1 to 100,000"),
        "resolution": (16 <= values["resolution"] <= 4096, "from 16 to 4096 px"),
        "max_block_fraction": (0 < largest <= 1, "above 0 and at most 1 (the longest side)"),
        "min_block_px": (
            1 <= values["min_block_px"] <= largest_px,
            f"from 1 px to the largest block size ({largest_px:g} px)",
        ),
        "islands": (1 <= values["islands"] <= 100, "from 1 to 100"),
        "population": (1 <= values["population"] <= 1000, "from 1 to 1000"),
        "generations": (1 <= values["generations"] <= 10**9, "from 1 to 1,000,000,000"),
        "migration_interval": (values["migration_interval"] >= 1, "1 generation or more"),
        "mutated_genes": (
            1 <= values["mutated_genes"] <= blocks,
            f"from 1 to the block count ({blocks:,})",
        ),
        "seed": (values["seed"] >= 0, "0 or more"),
    }
    return {name: limit for name, (is_met, limit) in limits.items() if not is_met}
