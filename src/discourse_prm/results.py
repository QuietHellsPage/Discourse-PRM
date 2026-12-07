"""Persisted metrics and training history for a PRM run."""

import json
from pathlib import Path
from typing import TypedDict, cast

RESULTS_FILENAME = "results.json"


class ExperimentResult(TypedDict):
    global_step: int
    train_metrics: dict[str, float]
    test_metrics: dict[str, float]
    log_history: list[dict[str, float]]


def load_results(output_dir: str | Path) -> ExperimentResult:
    """
    Read the results of a completed run.

    Args:
        output_dir: Directory containing results.json.

    Returns:
        Training and test metrics, step count, and log history.
    """
    path = Path(output_dir) / RESULTS_FILENAME
    return cast(ExperimentResult, json.loads(path.read_text(encoding="utf-8")))
