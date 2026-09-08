#!/usr/bin/env python3
"""Mean-centroid Spearman summaries from explicit tissue z-score/membership files.

This portable analysis consumes exported matrices; it does not recover the
unbundled inputs or establish the provenance of historical Figure S9A values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def make_centroids(zmat: pd.DataFrame, membership: pd.DataFrame, source: str):
    if not {"group_label", "cluster_id"} <= set(membership.columns):
        raise ValueError("Membership requires group_label and cluster_id columns.")
    if zmat.empty or zmat.index.has_duplicates or zmat.columns.has_duplicates:
        raise ValueError("The z-score matrix must be nonempty with unique tissues and genes.")
    if membership.empty or membership["group_label"].duplicated().any():
        raise ValueError("Membership must assign each tissue exactly once.")
    if membership[["group_label", "cluster_id"]].isna().any().any():
        raise ValueError("Membership labels cannot be missing.")
    if set(zmat.index) != set(membership["group_label"]):
        raise ValueError("Matrix tissues and membership tissues must match exactly.")
    if np.isinf(zmat.to_numpy(dtype=float)).any():
        raise ValueError("Infinite z-scores are not allowed; missing values may be NaN.")
    numeric_ids = pd.to_numeric(membership["cluster_id"], errors="raise")
    if not np.isfinite(numeric_ids).all() or (numeric_ids % 1 != 0).any():
        raise ValueError("cluster_id must contain consecutive positive integers.")
    ids = sorted(numeric_ids.astype(int).unique())
    if ids != list(range(1, len(ids) + 1)):
        raise ValueError("cluster_id must contain consecutive positive integers starting at 1.")
    membership = membership.assign(cluster_id=numeric_ids.astype(int))
    k = len(ids)
    rows, counts, labels = [], [], []
    for cluster in ids:
        tissues = membership.loc[membership.cluster_id == cluster, "group_label"].tolist()
        selected = zmat.loc[tissues]
        # Arithmetic mean across available tissue scores for each gene.
        rows.append(selected.mean(axis=0, skipna=True))
        counts.append(selected.notna().sum(axis=0))
        labels.append(f"{source}_Block{(cluster - 1) * k + cluster}")
    return pd.DataFrame(rows, index=labels), pd.DataFrame(counts, index=labels)


def compare_centroids(left: pd.DataFrame, right: pd.DataFrame, minimum_genes=3):
    shared = left.columns.intersection(right.columns, sort=False)
    rho = pd.DataFrame(np.nan, index=left.index, columns=right.index)
    counts = pd.DataFrame(0, index=left.index, columns=right.index, dtype=int)
    for a in left.index:
        for b in right.index:
            x = left.loc[a, shared].to_numpy(dtype=float)
            y = right.loc[b, shared].to_numpy(dtype=float)
            valid = np.isfinite(x) & np.isfinite(y)
            counts.loc[a, b] = int(valid.sum())
            if valid.sum() >= minimum_genes and np.ptp(x[valid]) > 0 and np.ptp(y[valid]) > 0:
                rho.loc[a, b] = float(spearmanr(x[valid], y[valid]).statistic)
    return rho, counts


def draw_summary(matrices, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True)
    for ax, (title, matrix) in zip(axes, matrices.items()):
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#eeeeee")
        im = ax.imshow(matrix.to_numpy(), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(matrix.shape[0]), matrix.index, fontsize=8)
        ax.set_title(title, fontsize=10)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix.iloc[i, j]
                ax.text(j, i, "NA" if pd.isna(value) else f"{value:.2f}",
                        ha="center", va="center", fontsize=9,
                        color="white" if pd.notna(value) and abs(value) > .55 else "black")
    fig.colorbar(im, ax=list(axes), label="Spearman correlation", shrink=.75)
    fig.savefig(output / "block_centroid_spearman.pdf")
    fig.savefig(output / "block_centroid_spearman.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for source in ("tcga", "gtex"):
        parser.add_argument(f"--{source}_zmat", type=Path, required=True,
                            help="TSV[.gz]: tissue rows, gene columns, first column is tissue ID")
        parser.add_argument(f"--{source}_clusters", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()
    inputs = [args.tcga_zmat, args.tcga_clusters, args.gtex_zmat, args.gtex_clusters]
    for path in inputs:
        if not path.is_file():
            parser.error(f"Input file not found: {path}")
    if args.out_dir.exists():
        parser.error("Choose a new output directory.")
    sources, nonmissing = {}, {}
    for name in ("TCGA", "GTEx"):
        prefix = name.lower()
        zmat = pd.read_csv(getattr(args, f"{prefix}_zmat"), sep="\t", index_col=0)
        membership = pd.read_csv(getattr(args, f"{prefix}_clusters"), sep="\t")
        sources[name], nonmissing[name] = make_centroids(zmat, membership, name)
    args.out_dir.mkdir(parents=True)
    matrices = {}
    for left, right, label in [("TCGA", "TCGA", "TCGA"), ("GTEx", "GTEx", "GTEx"),
                               ("TCGA", "GTEx", "TCGA_vs_GTEx")]:
        corr, counts = compare_centroids(sources[left], sources[right])
        corr.to_csv(args.out_dir / f"{label}_spearman.tsv", sep="\t", na_rep="NA")
        counts.to_csv(args.out_dir / f"{label}_shared_gene_counts.tsv", sep="\t")
        matrices[label] = corr
    for source in sources:
        sources[source].to_csv(args.out_dir / f"{source}_centroids.tsv", sep="\t", na_rep="NA")
        nonmissing[source].to_csv(args.out_dir / f"{source}_contributing_tissue_counts.tsv", sep="\t")
    provenance = {
        "analysis": "arithmetic_mean_of_available_tissue_zscores_per_cluster",
        "correlation": "pairwise_complete_shared_genes_Spearman_minimum_3_nonconstant",
        "interpretation": "Gene-wise centering and complementary clusters induce dependence.",
        "historical_figure_match": "not_established_by_this_run",
        "inputs": [{"file": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                   for p in inputs],
    }
    (args.out_dir / "run_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    draw_summary(matrices, args.out_dir)
    print(f"Wrote centroid matrices, pairwise gene counts and figure to {args.out_dir}")


if __name__ == "__main__":
    main()
