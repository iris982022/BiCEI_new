#!/usr/bin/env python3
"""Calculate the descriptive responsive-site fractions reported for ADAR-family perturbations."""

import argparse
import json
import os

import numpy as np
import pandas as pd


DEFAULT_REGULATORS = ("ADAR", "ADARB1", "ADARB2")
DEFAULT_MODES = ("knockout", "mean", "znegone")


def calculate_response_breadth(
    site_long: pd.DataFrame,
    regulators=DEFAULT_REGULATORS,
    modes=DEFAULT_MODES,
    quantile=0.75,
    expected_sites=0,
):
    required = {"gene_name", "perturb_mode", "target_site", "beta"}
    missing = required.difference(site_long.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    work = site_long.copy()
    if "group_name" in work.columns:
        work = work.loc[work["group_name"].astype(str).str.upper() == "ALL"].copy()
    work["gene_name"] = work["gene_name"].astype(str).str.upper()
    work["perturb_mode"] = work["perturb_mode"].astype(str).str.lower()
    work["beta"] = pd.to_numeric(work["beta"], errors="coerce")
    work = work.loc[
        work["gene_name"].isin(regulators) & work["perturb_mode"].isin(modes)
    ].copy()
    if work.empty:
        raise ValueError("No ADAR-family regulator/mode rows were found.")

    duplicate = work.duplicated(["gene_name", "perturb_mode", "target_site"], keep=False)
    if duplicate.any():
        raise ValueError("Duplicate regulator-mode-site rows were found in the input.")

    reference_sites = None
    for regulator in regulators:
        for mode in modes:
            current = set(
                work.loc[
                    (work["gene_name"] == regulator) & (work["perturb_mode"] == mode),
                    "target_site",
                ].astype(str)
            )
            if reference_sites is None:
                reference_sites = current
            elif current != reference_sites:
                raise ValueError(
                    "Every regulator-mode combination must contain the same retained editing sites."
                )

    n_sites = len(reference_sites or set())
    if n_sites == 0:
        raise ValueError("No retained editing sites were found.")
    if expected_sites and n_sites != int(expected_sites):
        raise ValueError(f"Expected {expected_sites} retained sites, found {n_sites}.")

    pooled = work["beta"].abs().to_numpy(dtype=float)
    pooled = pooled[np.isfinite(pooled)]
    if pooled.size == 0:
        raise ValueError("No finite coupling coefficients were found.")
    threshold = float(np.quantile(pooled, quantile))

    rows = []
    for regulator in regulators:
        for mode in modes:
            subset = work.loc[
                (work["gene_name"] == regulator) & (work["perturb_mode"] == mode), "beta"
            ]
            responsive = int((subset.abs() >= threshold).fillna(False).sum())
            rows.append(
                {
                    "regulator": regulator,
                    "perturb_mode": mode,
                    "n_retained_sites": n_sites,
                    "n_responsive_sites": responsive,
                    "responsive_fraction": responsive / n_sites,
                    "responsive_percent": 100.0 * responsive / n_sites,
                    "pooled_abs_beta_quantile": float(quantile),
                    "pooled_abs_beta_threshold": threshold,
                }
            )
    return pd.DataFrame(rows), threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site_long", required=True, help="Merged ratio.all.site.long.tsv[.gz] file.")
    parser.add_argument("--out", required=True, help="Output TSV path.")
    parser.add_argument("--quantile", type=float, default=0.75)
    parser.add_argument("--expected_sites", type=int, default=0)
    args = parser.parse_args()

    if not 0.0 <= args.quantile <= 1.0:
        raise ValueError("--quantile must lie between 0 and 1.")
    site_long = pd.read_csv(args.site_long, sep="\t", compression="infer")
    summary, threshold = calculate_response_breadth(
        site_long,
        quantile=args.quantile,
        expected_sites=args.expected_sites,
    )
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    summary.to_csv(args.out, sep="\t", index=False)
    with open(args.out + ".provenance.json", "w") as handle:
        json.dump(
            {
                "input": os.path.abspath(args.site_long),
                "definition": "absolute beta greater than or equal to the pooled quantile threshold",
                "quantile": args.quantile,
                "threshold": threshold,
                "expected_sites": args.expected_sites or None,
            },
            handle,
            indent=2,
        )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
