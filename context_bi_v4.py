"""Context metadata contract for the manuscript-aligned BiCEI model."""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd


CONDITION_MISSING_TOKEN = "nan"
MANUSCRIPT_CONDITION_FIELDS = [
    "source",
    "sample_type",
    "tissue",
    "tumor_or_disease",
]
MANUSCRIPT_CONDITION_VOCAB = [
    "GTEx|nan|nan|normal",
    "TCGA|nan|nan|tumor",
]

_MISSING_VALUES = {"", "na", "n/a", "nan", "none", "null", "unknown"}
_SOURCE_NAMES = {"gtex": "GTEx", "tcga": "TCGA"}


def _clean_value(value: object, missing_token: str = CONDITION_MISSING_TOKEN) -> str:
    if pd.isna(value):
        return missing_token
    cleaned = str(value).strip()
    if cleaned.lower() in _MISSING_VALUES:
        return missing_token
    if "|" in cleaned:
        raise ValueError("Context values cannot contain the reserved '|' delimiter.")
    return cleaned


def _clean_series(
    values: Iterable[object], missing_token: str = CONDITION_MISSING_TOKEN
) -> pd.Series:
    return pd.Series(values).map(lambda value: _clean_value(value, missing_token))


def _canonical_source(value: object, missing_token: str = CONDITION_MISSING_TOKEN) -> str:
    cleaned = _clean_value(value, missing_token)
    if cleaned == missing_token:
        raise ValueError("Every sample must have a source value (TCGA or GTEx).")
    canonical = _SOURCE_NAMES.get(cleaned.lower())
    if canonical is None:
        raise ValueError(f"Unsupported source {cleaned!r}; expected TCGA or GTEx.")
    return canonical


def prepare_condition_metadata(
    metadata: pd.DataFrame,
    *,
    missing_token: str = CONDITION_MISSING_TOKEN,
) -> pd.DataFrame:
    """Validate metadata and construct the exact two-key manuscript condition."""

    out = metadata.copy()
    out.columns = [str(column).strip() for column in out.columns]
    if "input_id" not in out.columns:
        raise ValueError("Context metadata must contain an input_id column.")
    out["input_id"] = _clean_series(out["input_id"], missing_token).to_numpy()
    if (out["input_id"] == missing_token).any():
        raise ValueError("Context metadata contains a missing input_id.")
    if out["input_id"].duplicated().any():
        examples = out.loc[out["input_id"].duplicated(keep=False), "input_id"].head(5).tolist()
        raise ValueError(f"Context metadata contains duplicate input_id values, for example: {examples}")

    if "source" not in out.columns:
        raise ValueError("Context metadata must contain a source column.")
    out["source"] = out["source"].map(lambda value: _canonical_source(value, missing_token))

    for column in ["project", "sample_type", "tissue", "tumor_or_disease"]:
        if column not in out.columns:
            out[column] = missing_token
        out[column] = _clean_series(out[column], missing_token).to_numpy()

    expected_status = out["source"].map({"GTEx": "normal", "TCGA": "tumor"})
    missing_status = out["tumor_or_disease"].eq(missing_token)
    out.loc[missing_status, "tumor_or_disease"] = expected_status.loc[missing_status]
    inconsistent = out["tumor_or_disease"].str.lower().ne(expected_status)
    if inconsistent.any():
        examples = out.loc[inconsistent, ["input_id", "source", "tumor_or_disease"]]
        raise ValueError(
            "The manuscript model requires GTEx/normal and TCGA/tumor source/status pairs; "
            f"inconsistent examples: {examples.head(5).to_dict(orient='records')}"
        )
    out["tumor_or_disease"] = expected_status

    # The released checkpoints were trained with missing sample_type and
    # tissue entries in the neural-condition serialization. Keep supplied
    # values for splitting and downstream analysis, but never let them expand
    # the two-row checkpoint vocabulary.
    out["cond_key"] = (
        out["source"]
        + f"|{missing_token}|{missing_token}|"
        + out["tumor_or_disease"]
    )
    out["neural_context_mode"] = "manuscript"
    return out


def context_counts(metadata: pd.DataFrame) -> Dict[str, int]:
    if "cond_key" not in metadata.columns:
        raise ValueError("cond_key is missing; call prepare_condition_metadata first.")
    counts = metadata["cond_key"].value_counts(sort=False).sort_index()
    return {str(key): int(value) for key, value in counts.items()}


def split_context_support(
    metadata: pd.DataFrame,
    train: np.ndarray,
    val: np.ndarray,
    test: np.ndarray,
) -> Dict[str, object]:
    """Describe and validate whether evaluation condition ids occur in training."""

    train_keys = set(metadata.iloc[train]["cond_key"].astype(str))
    val_keys = set(metadata.iloc[val]["cond_key"].astype(str))
    test_keys = set(metadata.iloc[test]["cond_key"].astype(str))
    return {
        "train": sorted(train_keys),
        "validation": sorted(val_keys),
        "test": sorted(test_keys),
        "unseen_in_validation": sorted(val_keys - train_keys),
        "unseen_in_test": sorted(test_keys - train_keys),
    }
