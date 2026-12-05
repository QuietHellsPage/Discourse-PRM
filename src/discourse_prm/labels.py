"""Shared mapping from PRM800K ratings to classifier labels."""

from enum import IntEnum


class Rating(IntEnum):
    INCORRECT = -1
    NEUTRAL = 0
    CORRECT = 1

    @property
    def label_id(self) -> int:
        """
        Map the source rating to a classifier label.

        Returns:
            The zero-based label used by the reward head.
        """
        return self.value - Rating.INCORRECT.value


LABEL_IDS = tuple(rating.label_id for rating in Rating)
