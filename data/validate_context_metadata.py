#!/usr/bin/env python3
"""Validate manuscript metadata and report the two source/status neural keys."""

from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd


REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from context_bi_v4 import (  # noqa: E402
    MANUSCRIPT_CONDITION_VOCAB,
    context_counts,
    prepare_condition_metadata,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata_tsv", required=True)
    parser.add_argument("--out_json", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = pd.read_csv(args.metadata_tsv, sep="\t", dtype=str)
    prepared = prepare_condition_metadata(raw)
    vocab = sorted(prepared["cond_key"].unique().tolist())
    report = {
        "metadata_tsv": os.path.abspath(args.metadata_tsv),
        "context_mode": "manuscript",
        "n_samples": int(len(prepared)),
        "n_neural_conditions": int(len(vocab)),
        "neural_condition_vocab": vocab,
        "neural_condition_counts": context_counts(prepared),
        "manuscript_checkpoint_compatible": bool(vocab == MANUSCRIPT_CONDITION_VOCAB),
    }
    print(json.dumps(report, indent=2))
    if args.out_json:
        output = os.path.abspath(args.out_json)
        os.makedirs(os.path.dirname(output), exist_ok=True)
        with open(output, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)


if __name__ == "__main__":
    main()
