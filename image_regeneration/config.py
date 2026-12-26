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
        if self.seed < 0:
            raise InputError(f"Seed must be 0 or more, got {self.seed}.")
