"""Audit shared evaluation entries before model-comparison metrics are computed."""

from hashlib import sha256
from typing import Mapping, Optional

import numpy as np


def audit_shared_evaluation(
    y_true: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    valid: Optional[np.ndarray] = None,
) -> dict:
    """Reject model-specific finite-value filtering on the shared evaluation mask.

    Non-finite values outside the mask are allowed. This audit records the current
    run's evaluation basis; it does not establish the provenance of older figures.
    """
    target = np.asarray(y_true)
    if target.ndim != 2:
        raise ValueError("Evaluation targets must be a two-dimensional sample-feature matrix.")
    if not predictions:
        raise ValueError("At least one model prediction is required for the evaluation audit.")
    if valid is None:
        mask = np.ones(target.shape, dtype=bool)
    else:
        validity = np.asarray(valid)
        if validity.shape != target.shape:
            raise ValueError("Evaluation validity mask and target shapes must match.")
        if not np.isfinite(validity).all() or not np.isin(validity, [0, 1]).all():
            raise ValueError("Evaluation validity mask must contain only finite binary values.")
        mask = validity > 0

    n_entries = int(np.count_nonzero(mask))
    if n_entries == 0:
        raise ValueError("The shared evaluation mask contains no eligible entries.")
    values = target[mask]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite targets occur on shared eligible evaluation entries.")
    for name, prediction in predictions.items():
        prediction = np.asarray(prediction)
        if prediction.shape != target.shape:
            raise ValueError(f"{name}: prediction shape does not match the evaluation targets.")
        if not np.isfinite(prediction[mask]).all():
            raise ValueError(
                f"{name}: non-finite predictions occur on shared eligible evaluation entries. "
                "Resolve the predictions before comparison; model-specific dropping is not allowed."
            )

    return {
        "sample_count": int(target.shape[0]),
        "feature_count": int(target.shape[1]),
        "evaluated_sample_count": int(np.count_nonzero(mask.any(axis=1))),
        "evaluated_feature_count": int(np.count_nonzero(mask.any(axis=0))),
        "n_evaluated_entries": n_entries,
        "target_mean": float(np.mean(values, dtype=np.float64)),
        "target_variance_ddof0": float(np.var(values, dtype=np.float64)),
        "validity_mask_sha256": sha256(np.ascontiguousarray(mask).tobytes()).hexdigest(),
        "models": list(predictions),
        "finite_predictions_on_all_eligible_entries": True,
    }
