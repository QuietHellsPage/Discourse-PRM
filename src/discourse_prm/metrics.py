"""Metrics for PRM step classification."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import EvalPrediction

from discourse_prm.labels import LABEL_IDS


def compute_metrics(prediction: EvalPrediction) -> dict[str, float]:
    """
    Measure PRM classification performance across the rating classes.

    Args:
        prediction: Class logits and reference labels from the Trainer.

    Returns:
        Accuracy and macro F1 under the keys accuracy and f1_macro.
    """
    labels = prediction.label_ids
    predicted = np.asarray(prediction.predictions).argmax(axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "f1_macro": float(
            f1_score(
                labels, predicted, labels=LABEL_IDS, average="macro", zero_division=0
            )
        ),
    }
