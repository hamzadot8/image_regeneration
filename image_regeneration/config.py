"""Validated settings for a run."""

from dataclasses import dataclass


class InputError(ValueError):
    """A file or setting the user can correct. The message is shown as is."""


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
    mutation_scale: float = 1.0  # multiplies the size of every mutation
    seed: int = 0

    def __post_init__(self) -> None:
        """Raise InputError for a value that cannot give a picture."""
        if not 1 <= self.block_count <= 100_000:
            raise InputError(f"Block count must be from 1 to 100000, got {self.block_count}.")
        if not 16 <= self.resolution <= 4096:
            raise InputError(f"Resolution must be from 16 to 4096 px, got {self.resolution}.")
        if not 0 < self.max_block_fraction <= 1:
            raise InputError(
                "Largest block size must be above 0 and at most 1 (the longest side), "
                f"got {self.max_block_fraction}."
            )
        largest_px = self.max_block_fraction * self.resolution
        if not 1 <= self.min_block_px <= largest_px:
            raise InputError(
                f"Smallest block size must be from 1 px to the largest block size "
                f"({largest_px:g} px), got {self.min_block_px:g} px."
            )
        if not 1 <= self.islands <= 100:
            raise InputError(f"Islands must be from 1 to 100, got {self.islands}.")
        if not 1 <= self.population <= 1000:
            raise InputError(f"Population must be from 1 to 1000, got {self.population}.")
        if self.generations < 1:
            raise InputError(f"Generations must be 1 or more, got {self.generations}.")
        if self.migration_interval < 1:
            raise InputError(
                f"Migration interval must be 1 generation or more, got {self.migration_interval}."
            )
        if not 1 <= self.mutated_genes <= self.block_count:
            raise InputError(
                f"Mutated genes per child must be from 1 to the block count "
                f"({self.block_count}), got {self.mutated_genes}."
            )
        if not 0 < self.mutation_scale <= 10:
            raise InputError(
                f"Mutation scale must be above 0 and at most 10, got {self.mutation_scale}."
            )
        if self.seed < 0:
            raise InputError(f"Seed must be 0 or more, got {self.seed}.")
