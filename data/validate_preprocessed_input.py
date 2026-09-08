"""Audit the manuscript-specific processed matrix before model splitting."""

from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np
import pandas as pd


EXPR_RE = re.compile(r"^expr\d+$", re.I)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_tsv", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--expected_samples", type=int, default=19690)
    parser.add_argument("--expected_expression_features", type=int, default=30694)
    parser.add_argument("--min_prevalence", type=float, default=0.95)
    parser.add_argument("--chunksize", type=int, default=128)
    return parser.parse_args()


def audit_expression_prevalence(data_tsv, chunksize=128):
    columns = pd.read_csv(data_tsv, sep="\t", nrows=0).columns.astype(str).tolist()
    expr_cols = [c for c in columns if EXPR_RE.match(c)]
    if not expr_cols:
        raise ValueError("No expression columns matching expr<integer> were found.")

    positive = np.zeros(len(expr_cols), dtype=np.int64)
    finite = np.zeros(len(expr_cols), dtype=np.int64)
    n_samples = 0
    for chunk in pd.read_csv(data_tsv, sep="\t", usecols=expr_cols, chunksize=chunksize):
        values = chunk.to_numpy(dtype=np.float64, copy=False)
        is_finite = np.isfinite(values)
        finite += is_finite.sum(axis=0)
        positive += (is_finite & (values > 0)).sum(axis=0)
        n_samples += len(chunk)

    prevalence = positive / max(n_samples, 1)
    return expr_cols, n_samples, finite, prevalence


def main():
    args = parse_args()
    if not 0.0 <= args.min_prevalence <= 1.0:
        raise ValueError("--min_prevalence must lie in [0, 1].")

    expr_cols, n_samples, finite, prevalence = audit_expression_prevalence(
        args.data_tsv, chunksize=args.chunksize
    )
    failing = np.flatnonzero(prevalence < args.min_prevalence)
    report = {
        "data_tsv": os.path.abspath(args.data_tsv),
        "n_samples": int(n_samples),
        "n_expression_features": int(len(expr_cols)),
        "minimum_required_prevalence": float(args.min_prevalence),
        "observed_minimum_prevalence": float(prevalence.min()),
        "observed_prevalence_quantiles": {
            str(q): float(np.quantile(prevalence, q)) for q in (0.0, 0.25, 0.5, 0.75, 1.0)
        },
        "n_features_below_threshold": int(len(failing)),
        "features_below_threshold_first_20": [expr_cols[i] for i in failing[:20]],
        "n_features_with_missing_values": int((finite < n_samples).sum()),
        "expected_samples": int(args.expected_samples),
        "expected_expression_features": int(args.expected_expression_features),
    }
    report["passed"] = bool(
        n_samples == args.expected_samples
        and len(expr_cols) == args.expected_expression_features
        and len(failing) == 0
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit("Processed input does not satisfy the manuscript preprocessing contract.")


if __name__ == "__main__":
    main()
