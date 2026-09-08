#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Project/tissue-level E->I beta module figures.

Main outputs
------------
Fig1:
    Gene-zscore Spearman correlation heatmap.
    - Uses top variable E genes.
    - Automatically selects project/tissue clusters by silhouette score.
    - White lines show cluster boundaries.
    - Fig1 uses RdBu_r.

Fig2A:
    Vertical signed paired bar plot for the most similar project/tissue pairs.
    - Pairs are selected from the Fig1 Spearman correlation matrix.
    - Each pair is drawn as an individual small panel.
    - Each panel shows only that pair's top E-gene contributors.
    - Positive beta z-scores extend upward; negative beta z-scores extend downward.
    - Each gene has two narrow bars for the two project/tissue members.
    - The two project/tissue members within each panel use two fixed colors:
        group1 = #adbd9a and group2 = #99aab5.
    - Positive beta z-scores extend upward; negative beta z-scores extend downward.
    - Color intensity softly reflects absolute beta-zscore strength.
    - Numeric beta-zscore values are annotated in bold black text.

Fig2B:
    Signed paired bar plot for the most divergent project/tissue pairs.
    - Same design as Fig2A.

Key design choices
------------------
1. All text remains editable in Illustrator:
       pdf.fonttype = 42
       ps.fonttype = 42
       svg.fonttype = "none"

2. Select the metadata column containing the intended tissue/project labels.
   For TCGA: project = cancer type.
   For GTEx: project = tissue.

Input
-----
    tcga_project_all_E_mean_beta.tsv.gz
    gtex_project_all_E_mean_beta.tsv.gz
"""

from __future__ import annotations

import argparse
import os
import textwrap
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.family": "Arial",
    "axes.unicode_minus": False,
})
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

MISSING_STRINGS = {"", "nan", "NaN", "NA", "N/A", "None", "none", "<NA>"}


FIG1_CMAP = "RdBu_r"

# Fig2 paired-member colors requested by the user.
# Direction is encoded by bar orientation, not by color:
#     beta_z > 0: bar extends upward
#     beta_z < 0: bar extends downward
# Colors distinguish the two project/tissue members inside every small panel:
#     group1 = first project/tissue in the selected pair
#     group2 = second project/tissue in the selected pair
PAIR1_BAR_COLOR = "#adbd9a"
PAIR2_BAR_COLOR = "#99aab5"

# ============================================================
# Arguments
# ============================================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Final automatic project/tissue beta module figures with vertical signed paired-bar pair-level E-gene drivers."
    )

    ap.add_argument("--tcga_all", required=True)
    ap.add_argument("--gtex_all", required=True)
    ap.add_argument("--out_dir", required=True)

    ap.add_argument(
        "--group_col",
        default="project",
        choices=["project", "tissue"],
        help="Metadata column containing the intended tissue/project labels.",
    )

    ap.add_argument(
        "--top_variable_genes",
        type=int,
        default=1000,
        help="Top variable E genes used for gene-zscore Spearman correlation.",
    )

    ap.add_argument(
        "--variable_metric",
        choices=["mad", "std", "iqr"],
        default="mad",
        help="Metric used to select variable E genes.",
    )

    ap.add_argument(
        "--max_missing_fraction",
        type=float,
        default=0.2,
        help="Maximum missing fraction allowed for genes.",
    )

    ap.add_argument(
        "--auto_max_clusters",
        type=int,
        default=12,
        help="Maximum cluster number considered during automatic cluster selection.",
    )

    ap.add_argument(
        "--auto_min_cluster_size",
        type=int,
        default=3,
        help="Minimum allowed project/tissue number in each automatic cluster.",
    )

    ap.add_argument(
        "--expected_tcga_clusters",
        type=int,
        default=2,
        help="Expected number of TCGA project clusters, not matrix blocks; set to 0 to disable the audit.",
    )

    ap.add_argument(
        "--expected_gtex_clusters",
        type=int,
        default=3,
        help="Expected number of GTEx tissue clusters, not matrix blocks; set to 0 to disable the audit.",
    )

    ap.add_argument(
        "--top_pair_n",
        type=int,
        default=5,
        help="Number of representative project/tissue pairs selected from Fig1.",
    )

    ap.add_argument(
        "--top_genes_per_pair",
        type=int,
        default=5,
        help="Number of E genes selected for each representative pair.",
    )

    ap.add_argument(
        "--pair_mode",
        choices=["balanced", "top_abs", "top_positive", "top_negative"],
        default="balanced",
        help=(
            "Pair selection mode. "
            "balanced = strongest positive plus strongest negative pairs. "
            "top_abs = largest absolute Spearman correlations. "
            "top_positive = most positively correlated pairs. "
            "top_negative = most negatively correlated pairs."
        ),
    )

    ap.add_argument(
        "--zlim",
        type=float,
        default=1.5,
        help="Color-strength saturation limit for Fig2 beta z-score. Smaller values make bars darker. 0 = auto.",
    )

    ap.add_argument(
        "--font_family",
        default="Arial",
        help="Font family used in figures. Default: Arial.",
    )

    ap.add_argument("--dpi", type=int, default=300)

    return ap.parse_args()


# ============================================================
# Utilities
# ============================================================

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def read_table(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path, sep="\t", compression="infer", low_memory=False)


def savefig(fig: plt.Figure, out_prefix: str, dpi: int) -> None:
    fig.savefig(out_prefix + ".pdf", bbox_inches="tight")
    fig.savefig(out_prefix + ".svg", bbox_inches="tight")
    fig.savefig(out_prefix + ".png", dpi=dpi, bbox_inches="tight")


def clean_numeric(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["mean_beta", "abs_mean_beta", "mean_abs_beta", "n_beta"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def add_gene_label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "E_gene_name" not in df.columns or "E_gene_id" not in df.columns:
        raise KeyError("Input table must contain E_gene_name and E_gene_id.")

    name = df["E_gene_name"].astype("string").fillna("").astype(str)
    gid = df["E_gene_id"].astype("string").fillna("").astype(str)

    bad = name.str.strip().isin(MISSING_STRINGS)
    df["gene_label"] = np.where(bad, gid, name)

    return df


def add_group_label(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    df = df.copy()

    if group_col not in df.columns:
        raise KeyError(f"Input table missing group column: {group_col}")

    label = df[group_col].astype("string").fillna("nan").astype(str)
    bad = label.str.strip().isin(MISSING_STRINGS)

    if bad.all() and group_col == "tissue" and "project" in df.columns:
        print("[WARN] tissue column is empty. Fallback to project column.")
        label = df["project"].astype("string").fillna("nan").astype(str)

    df["group_label"] = label
    return df


def wrap_label(x: str, width: int = 13) -> str:
    x = str(x)
    if len(x) <= width:
        return x
    return "\n".join(textwrap.wrap(x, width=width, break_long_words=False, break_on_hyphens=True))


def short_label(x: str, max_len: int = 28) -> str:
    x = str(x)
    if len(x) <= max_len:
        return x
    return x[:max_len - 1] + "…"


# ============================================================
# Load and prepare data
# ============================================================

def load_source_table(path: str, source: str, group_col: str) -> pd.DataFrame:
    df = read_table(path)

    required = [
        "source",
        "project",
        "E_gene_name",
        "E_gene_id",
        "mean_beta",
        "mean_abs_beta",
        "n_beta",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"{source} table missing required columns: {missing}")

    df = df[df["source"].astype(str) == source].copy()
    df = clean_numeric(add_gene_label(add_group_label(df, group_col)))

    df["source"] = source
    df["group_label"] = df["group_label"].astype(str)

    # Weighted collapse in case duplicated gene labels exist within one group.
    df["w"] = df["n_beta"].fillna(1.0).clip(lower=1.0)
    df["sum_w_beta"] = df["mean_beta"] * df["w"]
    df["sum_w_abs_beta"] = df["mean_abs_beta"] * df["w"]

    out = (
        df.groupby(["source", "group_label", "gene_label"], as_index=False, dropna=False)
        .agg(
            E_gene_name=("E_gene_name", "first"),
            E_gene_id=("E_gene_id", "first"),
            sum_w_beta=("sum_w_beta", "sum"),
            sum_w_abs_beta=("sum_w_abs_beta", "sum"),
            w=("w", "sum"),
            n_beta=("n_beta", "sum"),
        )
    )

    out["mean_beta"] = out["sum_w_beta"] / out["w"]
    out["mean_abs_beta"] = out["sum_w_abs_beta"] / out["w"]
    out["abs_mean_beta"] = out["mean_beta"].abs()

    return out


def build_matrix(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    return df.pivot_table(
        index="group_label",
        columns="gene_label",
        values=value_col,
        aggfunc="mean",
    )


# ============================================================
# Gene selection and z-score
# ============================================================

def gene_variability_stats(mat: pd.DataFrame) -> pd.DataFrame:
    med = mat.median(axis=0, skipna=True)
    q75 = mat.quantile(0.75, axis=0)
    q25 = mat.quantile(0.25, axis=0)

    stats = pd.DataFrame({
        "gene_label": mat.columns.astype(str),
        "missing_fraction": mat.isna().mean(axis=0).values,
        "std": mat.std(axis=0, skipna=True).values,
        "mad": mat.subtract(med, axis="columns").abs().median(axis=0, skipna=True).values,
        "iqr": (q75 - q25).values,
        "mean": mat.mean(axis=0, skipna=True).values,
        "median": med.values,
        "min": mat.min(axis=0, skipna=True).values,
        "max": mat.max(axis=0, skipna=True).values,
    })
    stats["direction_range"] = stats["max"] - stats["min"]

    return stats


def select_top_variable_genes(
    mat: pd.DataFrame,
    top_n: int,
    variable_metric: str,
    max_missing_fraction: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    stats = gene_variability_stats(mat)

    stats = stats.loc[
        (stats["missing_fraction"] <= float(max_missing_fraction))
        & (stats["std"].fillna(0) > 0)
    ].copy()

    stats[variable_metric] = pd.to_numeric(
        stats[variable_metric],
        errors="coerce",
    ).fillna(0)

    stats = stats.sort_values(
        [variable_metric, "direction_range", "gene_label"],
        ascending=[False, False, True],
    )

    if int(top_n) > 0:
        stats = stats.head(int(top_n))

    genes = stats["gene_label"].astype(str).tolist()
    mat_sel = mat.reindex(columns=genes)

    return mat_sel, stats, genes


def gene_zscore_matrix(mat: pd.DataFrame) -> pd.DataFrame:
    mean = mat.mean(axis=0, skipna=True)
    sd = mat.std(axis=0, skipna=True).replace(0, np.nan)
    return mat.subtract(mean, axis="columns").divide(sd, axis="columns")


def spearman_group_correlation(mat_group_gene: pd.DataFrame) -> pd.DataFrame:
    return mat_group_gene.T.corr(method="spearman")


# ============================================================
# Clustering for Fig1
# ============================================================

def similarity_to_distance(sim: pd.DataFrame) -> np.ndarray:
    arr = sim.fillna(0).to_numpy(dtype=float)
    arr = np.clip(arr, -1.0, 1.0)
    dist = (1.0 - arr) / 2.0
    np.fill_diagonal(dist, 0.0)
    return dist


def silhouette_from_distance(dist: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels)
    n = len(labels)
    scores = []

    for i in range(n):
        same = labels == labels[i]
        other = labels != labels[i]

        if same.sum() <= 1 or other.sum() == 0:
            continue

        a = dist[i, same].sum() / (same.sum() - 1)

        b_vals = []
        for lab in np.unique(labels[other]):
            idx = labels == lab
            b_vals.append(dist[i, idx].mean())

        if not b_vals:
            continue

        b = min(b_vals)
        denom = max(a, b)
        scores.append(0.0 if denom <= 0 else (b - a) / denom)

    if not scores:
        return np.nan

    return float(np.mean(scores))


def auto_cluster_similarity(
    sim: pd.DataFrame,
    max_clusters: int,
    min_cluster_size: int,
) -> Tuple[List[str], pd.DataFrame, pd.DataFrame]:
    try:
        from scipy.cluster.hierarchy import linkage, leaves_list, fcluster
        from scipy.spatial.distance import squareform
    except Exception as e:
        raise ImportError("scipy is required for automatic clustering.") from e

    labels = sim.index.astype(str).tolist()
    n = len(labels)

    dist = similarity_to_distance(sim)
    condensed = squareform(dist, checks=False)
    z = linkage(condensed, method="average")

    leaves = leaves_list(z)
    order = [labels[i] for i in leaves]

    max_k = min(int(max_clusters), n - 1)
    min_k = 2 if n >= 4 else 1

    rows = []
    best_k = None
    best_score = -np.inf
    best_raw_labels = None

    for k in range(min_k, max_k + 1):
        raw = fcluster(z, t=k, criterion="maxclust")
        unique, counts = np.unique(raw, return_counts=True)

        if len(unique) != k:
            continue

        if counts.min() < int(min_cluster_size):
            continue

        score = silhouette_from_distance(dist, raw)

        rows.append({
            "k": k,
            "silhouette": score,
            "min_cluster_size": int(counts.min()),
            "max_cluster_size": int(counts.max()),
        })

        if np.isfinite(score) and score > best_score:
            best_score = score
            best_k = k
            best_raw_labels = raw

    if best_k is None:
        if n >= 4:
            best_k = 2
            best_raw_labels = fcluster(z, t=2, criterion="maxclust")
            rows.append({
                "k": best_k,
                "silhouette": silhouette_from_distance(dist, best_raw_labels),
                "min_cluster_size": int(pd.Series(best_raw_labels).value_counts().min()),
                "max_cluster_size": int(pd.Series(best_raw_labels).value_counts().max()),
                "fallback": True,
            })
        else:
            best_k = 1
            best_raw_labels = np.ones(n, dtype=int)

    raw_map = dict(zip(labels, best_raw_labels))
    ordered_raw = [raw_map[g] for g in order]

    raw_to_pattern = {}
    next_id = 1
    pattern_ids = []

    for raw_id in ordered_raw:
        if raw_id not in raw_to_pattern:
            raw_to_pattern[raw_id] = next_id
            next_id += 1
        pattern_ids.append(raw_to_pattern[raw_id])

    cluster_df = pd.DataFrame({
        "group_label": order,
        "cluster_id": pattern_ids,
        "raw_cluster_id": ordered_raw,
        "order": np.arange(len(order)) + 1,
    })

    score_df = pd.DataFrame(rows)

    return order, cluster_df, score_df


def cluster_boundaries(cluster_df: pd.DataFrame) -> List[int]:
    clusters = cluster_df["cluster_id"].tolist()
    out = []

    for i in range(1, len(clusters)):
        if clusters[i] != clusters[i - 1]:
            out.append(i)

    return out


# ============================================================
# Pair selection and gene contribution
# ============================================================

def matrix_pairs(sim: pd.DataFrame, source: str, metric_name: str) -> pd.DataFrame:
    labels = sim.index.astype(str).tolist()
    rows = []

    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a = labels[i]
            b = labels[j]
            rho = sim.loc[a, b]
            rows.append({
                "source": source,
                "metric": metric_name,
                "group1": a,
                "group2": b,
                "spearman": rho,
                "abs_spearman": abs(rho),
            })

    return pd.DataFrame(rows)


def export_similarity_tables(
    sim: pd.DataFrame,
    source: str,
    metric_name: str,
    out_dir: str,
) -> pd.DataFrame:
    pairs = matrix_pairs(sim, source, metric_name)

    pairs.to_csv(
        os.path.join(out_dir, f"{source}_{metric_name}_pairs_all.tsv"),
        sep="\t",
        index=False,
    )

    pairs.sort_values("spearman", ascending=False).head(50).to_csv(
        os.path.join(out_dir, f"{source}_{metric_name}_highest_positive_pairs_top50.tsv"),
        sep="\t",
        index=False,
    )

    pairs.sort_values("spearman", ascending=True).head(50).to_csv(
        os.path.join(out_dir, f"{source}_{metric_name}_highest_negative_pairs_top50.tsv"),
        sep="\t",
        index=False,
    )

    pairs.sort_values("abs_spearman", ascending=False).head(50).to_csv(
        os.path.join(out_dir, f"{source}_{metric_name}_highest_abs_pairs_top50.tsv"),
        sep="\t",
        index=False,
    )

    return pairs


def select_representative_pairs(
    pair_df: pd.DataFrame,
    top_n: int,
    mode: str,
) -> pd.DataFrame:
    pair_df = pair_df.copy()

    if mode == "top_abs":
        out = pair_df.sort_values(
            ["abs_spearman", "group1", "group2"],
            ascending=[False, True, True],
        ).head(int(top_n)).copy()

    elif mode == "top_positive":
        out = pair_df.sort_values(
            ["spearman", "group1", "group2"],
            ascending=[False, True, True],
        ).head(int(top_n)).copy()

    elif mode == "top_negative":
        out = pair_df.sort_values(
            ["spearman", "group1", "group2"],
            ascending=[True, True, True],
        ).head(int(top_n)).copy()

    elif mode == "balanced":
        n_pos = int(np.ceil(int(top_n) / 2))
        n_neg = int(top_n) - n_pos

        pos = (
            pair_df[pair_df["spearman"] > 0]
            .sort_values(["spearman", "group1", "group2"], ascending=[False, True, True])
            .head(n_pos)
        )

        neg = (
            pair_df[pair_df["spearman"] < 0]
            .sort_values(["spearman", "group1", "group2"], ascending=[True, True, True])
            .head(n_neg)
        )

        out = pd.concat([pos, neg], ignore_index=True)

        if len(out) < int(top_n):
            used = set(zip(out["group1"], out["group2"]))
            fill = pair_df.copy()
            fill["used"] = list(zip(fill["group1"], fill["group2"]))
            fill = fill[~fill["used"].isin(used)].copy()
            fill = fill.sort_values(
                ["abs_spearman", "group1", "group2"],
                ascending=[False, True, True],
            ).head(int(top_n) - len(out))
            out = pd.concat([out, fill.drop(columns=["used"])], ignore_index=True)

    else:
        raise ValueError(f"Unsupported pair mode: {mode}")

    out = out.sort_values(
        ["abs_spearman", "spearman"],
        ascending=[False, False],
    ).reset_index(drop=True)

    out["pair_rank"] = np.arange(len(out)) + 1
    out["pair_type"] = np.where(out["spearman"] >= 0, "positive", "negative")
    out["pair_label"] = (
        "P" + out["pair_rank"].astype(str)
        + " | rho=" + out["spearman"].map(lambda x: f"{x:.2f}")
        + " | " + out["group1"].astype(str)
        + " vs " + out["group2"].astype(str)
    )

    return out


def spearman_gene_contribution_for_pair(
    zmat: pd.DataFrame,
    group1: str,
    group2: str,
    pair_corr: float,
    top_genes: int,
) -> pd.DataFrame:
    x = zmat.loc[group1].copy()
    y = zmat.loc[group2].copy()

    valid = x.notna() & y.notna()
    x = x[valid]
    y = y[valid]

    # Spearman correlation is Pearson correlation of ranks across genes.
    rx = x.rank(method="average")
    ry = y.rank(method="average")

    zx = (rx - rx.mean()) / rx.std(ddof=0)
    zy = (ry - ry.mean()) / ry.std(ddof=0)

    contribution = zx * zy

    tmp = pd.DataFrame({
        "gene_label": x.index.astype(str),
        "beta_z_group1": x.values,
        "beta_z_group2": y.values,
        "rank_z_group1": zx.values,
        "rank_z_group2": zy.values,
        "spearman_contribution": contribution.values,
    })

    # Positive pair: genes with positive contribution support similarity.
    # Negative pair: genes with negative contribution support anti-correlation.
    if pair_corr >= 0:
        tmp["target_contribution"] = tmp["spearman_contribution"]
    else:
        tmp["target_contribution"] = -tmp["spearman_contribution"]

    tmp = tmp.sort_values(
        ["target_contribution", "gene_label"],
        ascending=[False, True],
    ).head(int(top_genes)).copy()

    tmp["abs_spearman_contribution"] = tmp["spearman_contribution"].abs()

    return tmp


def build_pair_driver_tables(
    zmat: pd.DataFrame,
    pair_df: pd.DataFrame,
    source: str,
    top_genes_per_pair: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    driver_rows = []
    plot_rows = []

    for _, row in pair_df.iterrows():
        g1 = row["group1"]
        g2 = row["group2"]
        rho = float(row["spearman"])

        drivers = spearman_gene_contribution_for_pair(
            zmat=zmat,
            group1=g1,
            group2=g2,
            pair_corr=rho,
            top_genes=top_genes_per_pair,
        )

        drivers.insert(0, "source", source)
        drivers.insert(1, "pair_rank", int(row["pair_rank"]))
        drivers.insert(2, "pair_label", row["pair_label"])
        drivers.insert(3, "pair_type", row["pair_type"])
        drivers.insert(4, "group1", g1)
        drivers.insert(5, "group2", g2)
        drivers.insert(6, "spearman", rho)

        driver_rows.append(drivers)

        for _, d in drivers.iterrows():
            gene = d["gene_label"]

            plot_rows.append({
                "source": source,
                "pair_rank": int(row["pair_rank"]),
                "pair_label": row["pair_label"],
                "pair_type": row["pair_type"],
                "spearman": rho,
                "group_label": g1,
                "pair_member": "group1",
                "gene_label": gene,
                "beta_z": d["beta_z_group1"],
                "spearman_contribution": d["spearman_contribution"],
            })

            plot_rows.append({
                "source": source,
                "pair_rank": int(row["pair_rank"]),
                "pair_label": row["pair_label"],
                "pair_type": row["pair_type"],
                "spearman": rho,
                "group_label": g2,
                "pair_member": "group2",
                "gene_label": gene,
                "beta_z": d["beta_z_group2"],
                "spearman_contribution": d["spearman_contribution"],
            })

    driver_df = pd.concat(driver_rows, ignore_index=True) if driver_rows else pd.DataFrame()
    plot_df = pd.DataFrame(plot_rows)

    return driver_df, plot_df


# ============================================================
# Plot Fig1
# ============================================================

def plot_correlation_heatmap(
    tcga_sim: pd.DataFrame,
    gtex_sim: pd.DataFrame,
    tcga_clusters: pd.DataFrame,
    gtex_clusters: pd.DataFrame,
    out_prefix: str,
    dpi: int,
) -> None:
    tcga_order = tcga_clusters["group_label"].astype(str).tolist()
    gtex_order = gtex_clusters["group_label"].astype(str).tolist()

    tcga_plot = tcga_sim.loc[tcga_order, tcga_order]
    gtex_plot = gtex_sim.loc[gtex_order, gtex_order]

    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(15.8, 6.8),
        gridspec_kw={"wspace": 0.23},
    )

    im = None

    for ax, mat, source, clust_df in [
        (axes[0], tcga_plot, "TCGA", tcga_clusters),
        (axes[1], gtex_plot, "GTEx", gtex_clusters),
    ]:
        im = ax.imshow(
            mat.to_numpy(dtype=float),
            cmap=FIG1_CMAP,
            vmin=-1,
            vmax=1,
            interpolation="nearest",
            aspect="auto",
            origin="upper",
        )

        labels = mat.index.astype(str).tolist()
        n = len(labels)
        k = clust_df["cluster_id"].nunique()

        ax.set_title(f"{source} ({k} clusters)", fontsize=12, fontweight="bold", pad=8)
        ax.set_xticks(np.arange(n))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticks(np.arange(n))
        ax.set_yticklabels(labels, fontsize=7)

        ax.tick_params(axis="both", length=0)

        for b in cluster_boundaries(clust_df):
            ax.axhline(b - 0.5, color="white", linewidth=1.6)
            ax.axvline(b - 0.5, color="white", linewidth=1.6)

        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    fig.suptitle(
        "Project/tissue similarity of gene-zscored E-gene beta patterns",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    cbar = fig.colorbar(im, ax=axes, fraction=0.026, pad=0.025)
    cbar.set_label("Spearman correlation", fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    savefig(fig, out_prefix, dpi)
    plt.close(fig)


# ============================================================
# Plot Fig2A / Fig2B: signed paired bar plots
# ============================================================

def prepare_pair_panel_data(sub: pd.DataFrame) -> Tuple[List[str], str, str, pd.DataFrame]:
    """
    Convert one selected project/tissue pair into a gene x two-group matrix.

    Rows:
        selected E genes for this pair
    Columns:
        group1 and group2 from the selected pair
    Values:
        gene-wise beta z-score
    """
    sub = sub.copy()

    genes: List[str] = []
    for g in sub["gene_label"].astype(str).tolist():
        if g not in genes:
            genes.append(g)

    groups = (
        sub[["group_label", "pair_member"]]
        .drop_duplicates()
        .sort_values("pair_member")
        ["group_label"]
        .astype(str)
        .tolist()
    )

    if len(groups) != 2:
        raise ValueError(
            f"Each selected pair should contain exactly two groups, but got {len(groups)}."
        )

    g1, g2 = groups[0], groups[1]
    mat = pd.DataFrame(index=genes, columns=[g1, g2], dtype=float)

    for _, r in sub.iterrows():
        mat.loc[str(r["gene_label"]), str(r["group_label"])] = float(r["beta_z"])

    return genes, g1, g2, mat


def blend_with_white(hex_color: str, strength: float) -> Tuple[float, float, float, float]:
    """
    Blend a base color with white.

    strength = 0 gives white.
    strength = 1 gives the original base color.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    base = np.array(to_rgb(hex_color), dtype=float)
    white = np.ones(3, dtype=float)
    rgb = white * (1.0 - strength) + base * strength
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)


def signed_bar_color(value: float, color_vmax: float, member: str) -> Tuple[float, float, float, float]:
    """
    Within-pair member color with a soft |beta_z| strength gradient.

    group1 uses #adbd9a.
    group2 uses #99aab5.

    Direction is not encoded by color. Direction is encoded by bar orientation:
        positive values extend upward; negative values extend downward.
    """
    base_color = PAIR1_BAR_COLOR if member == "group1" else PAIR2_BAR_COLOR

    if not np.isfinite(value):
        return (0.92, 0.92, 0.92, 1.0)

    denom = max(float(color_vmax), 1e-9)
    raw_strength = np.clip(abs(float(value)) / denom, 0.0, 1.0)

    # Keep all bars visible while retaining a clear but not harsh strength gradient.
    strength = 0.48 + 0.52 * raw_strength

    return blend_with_white(base_color, strength)


def nice_symmetric_axis_limit(values: np.ndarray) -> float:
    """Return a compact symmetric x-axis limit for signed beta-zscore bars."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:
        return 3.0

    max_abs = float(np.nanmax(np.abs(values)))
    if not np.isfinite(max_abs) or max_abs <= 0:
        return 3.0

    # Keep the visual scale close to -3 to +3.
    # If a few values are slightly beyond 3, allow a small margin without making panels too wide.
    if max_abs <= 3.0:
        return 3.0
    if max_abs <= 3.2:
        return 3.2
    return float(np.ceil(max_abs * 10.0) / 10.0 + 0.05)


def draw_one_signed_pair_panel(
    ax,
    sub: pd.DataFrame,
    source: str,
    axis_vmax: float,
    color_vmax: float,
):
    """
    Draw one vertical signed paired-bar panel for one selected pair.

    Design requested by the user:
        x-axis = five selected E genes
        y-axis = gene-wise beta z-score, fixed to approximately -3 to +3
        beta_z > 0 extends upward
        beta_z < 0 extends downward

    Each gene has two bars:
        left bar  = first project/tissue in the pair
        right bar = second project/tissue in the pair

    Color:
        group1 = #adbd9a
        group2 = #99aab5
        A soft within-color strength gradient encodes |beta_z|.
    """
    sub = sub.copy()

    pair_rank = int(sub["pair_rank"].iloc[0])
    rho = float(sub["spearman"].iloc[0])

    genes, g1, g2, mat = prepare_pair_panel_data(sub)

    x = np.arange(len(genes), dtype=float)
    v1 = mat[g1].to_numpy(dtype=float)
    v2 = mat[g2].to_numpy(dtype=float)

    # Narrower bars give cleaner SCI-style spacing and reduce visual crowding.
    bar_width = 0.24
    x_offset = 0.145

    colors1 = [signed_bar_color(v, color_vmax, "group1") for v in v1]
    colors2 = [signed_bar_color(v, color_vmax, "group2") for v in v2]

    # No dark bar borders: cleaner vector output and less visual clutter.

    # Clip only for drawing so the fixed -3 to +3 axis stays clean.
    # The numeric labels still show the true beta_z values.
    draw_v1 = np.clip(v1, -axis_vmax, axis_vmax)
    draw_v2 = np.clip(v2, -axis_vmax, axis_vmax)

    ax.bar(
        x - x_offset,
        draw_v1,
        width=bar_width,
        color=colors1,
        edgecolor="none",
        linewidth=0.0,
        zorder=3,
    )

    ax.bar(
        x + x_offset,
        draw_v2,
        width=bar_width,
        color=colors2,
        edgecolor="none",
        linewidth=0.0,
        zorder=3,
    )

    # Zero baseline and subtle reference lines.
    ax.axhline(0, color="0.28", linewidth=0.85, zorder=4)
    ax.grid(axis="y", color="0.91", linewidth=0.55, zorder=0)

    # Light dashed separators between the five gene groups.
    # This replaces the previous row separators after rotating the plot orientation.
    for k in range(len(genes) - 1):
        ax.axvline(
            k + 0.5,
            color="0.84",
            linewidth=0.60,
            linestyle=(0, (2.0, 2.4)),
            zorder=1,
        )

    # Numeric beta-zscore labels placed at the two ends of the bars.
    # Positive bars: labels just above the bar end.
    # Negative bars: labels just below the bar end.
    label_pad = 0.055 * axis_vmax
    label_top = axis_vmax * 0.965
    label_bottom = -axis_vmax * 0.965

    def add_value_label(v: float, xx: float) -> None:
        if not np.isfinite(v):
            return

        v_draw = float(np.clip(v, -axis_vmax, axis_vmax))
        if v >= 0:
            y_text = min(v_draw + label_pad, label_top)
            va = "bottom" if y_text < label_top else "top"
        else:
            y_text = max(v_draw - label_pad, label_bottom)
            va = "top" if y_text > label_bottom else "bottom"

        ax.text(
            xx,
            y_text,
            f"{v:.1f}",
            ha="center",
            va=va,
            fontsize=7.6,
            fontweight="bold",
            color="black",
            rotation=0,
            zorder=5,
        )

    for i, v in enumerate(v1):
        add_value_label(v, x[i] - x_offset)
    for i, v in enumerate(v2):
        add_value_label(v, x[i] + x_offset)

    ax.set_xlim(-0.50, len(genes) - 1 + 0.50)
    ax.set_ylim(-axis_vmax, axis_vmax)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [wrap_label(g, width=9) for g in genes],
        fontsize=7.3,
        rotation=0,
        ha="center",
    )

    yticks = np.array([-3.0, -1.5, 0.0, 1.5, 3.0])
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{t:.1f}" if abs(t) > 1e-9 else "0" for t in yticks], fontsize=7.8)

    ax.tick_params(axis="both", length=0)

    ax.set_title(
        f"P{pair_rank}   Spearman = {rho:.2f}",
        fontsize=9.5,
        fontweight="bold",
        pad=14,
    )

    # Per-panel legend: the two colors correspond to the two project/tissue members.
    # Place it above each panel so TCGA/GTEx color is not implied.
    handles = [
        Patch(facecolor=PAIR1_BAR_COLOR, edgecolor="none", linewidth=0.0, label=short_label(g1, 18)),
        Patch(facecolor=PAIR2_BAR_COLOR, edgecolor="none", linewidth=0.0, label=short_label(g2, 18)),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.115),
        ncol=2,
        frameon=False,
        fontsize=7.2,
        handlelength=1.05,
        handleheight=0.70,
        columnspacing=0.90,
        borderaxespad=0.0,
    )

    # Small source tag only identifies the column; color does not encode source.
    ax.text(
        0.018,
        0.965,
        source,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.8,
        fontweight="bold",
        color="0.28",
        bbox=dict(
            boxstyle="round,pad=0.15",
            facecolor="white",
            edgecolor="0.78",
            linewidth=0.45,
            alpha=0.92,
        ),
        zorder=6,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_linewidth(0.72)
        ax.spines[side].set_color("0.24")


def plot_signed_pair_type(
    tcga_plot_df: pd.DataFrame,
    gtex_plot_df: pd.DataFrame,
    pair_type: str,
    title: str,
    out_prefix: str,
    dpi: int,
    zlim: float,
) -> None:
    """
    Plot selected positive or negative pairs as vertical signed paired-bar panels.

    x-axis:
        five selected E genes
    y-axis:
        gene-wise beta z-score from -3 to +3

    Positive beta_z values extend upward.
    Negative beta_z values extend downward.
    No Fig2 colorbar is used. Within each panel, the two bar colors distinguish
    the two project/tissue members, and color intensity softly reflects |beta_z|.
    """
    tcga_sub = tcga_plot_df[tcga_plot_df["pair_type"] == pair_type].copy()
    gtex_sub = gtex_plot_df[gtex_plot_df["pair_type"] == pair_type].copy()

    if tcga_sub.empty and gtex_sub.empty:
        print(f"[WARN] No {pair_type} pairs. Skip {out_prefix}.")
        return

    vals = pd.concat(
        [tcga_sub["beta_z"], gtex_sub["beta_z"]],
        ignore_index=True,
    ).to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]

    # Requested fixed vertical beta-zscore axis.
    # This makes the -3 to +3 distance visually compact and comparable across panels.
    axis_vmax = 3.0

    # zlim controls color-strength saturation only, not the y-axis limit.
    # Smaller values make the within-color strength gradient more visible.
    if float(zlim) > 0:
        color_vmax = float(zlim)
    else:
        color_vmax = min(max(np.nanquantile(np.abs(vals), 0.75), 1.2), 2.2) if len(vals) else 1.5

    tcga_pairs = (
        tcga_sub[["pair_rank"]]
        .drop_duplicates()
        .sort_values("pair_rank")["pair_rank"]
        .tolist()
    )

    gtex_pairs = (
        gtex_sub[["pair_rank"]]
        .drop_duplicates()
        .sort_values("pair_rank")["pair_rank"]
        .tolist()
    )

    n_rows = max(len(tcga_pairs), len(gtex_pairs), 1)

    # More compact panel height because the -3 to +3 axis is now vertical.
    fig_h = max(3.9, 2.02 * n_rows + 1.00)

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=2,
        figsize=(11.4, fig_h),
        gridspec_kw={"wspace": 0.24, "hspace": 0.82},
    )

    if n_rows == 1:
        axes = np.array([axes])

    for i in range(n_rows):
        for j, (source, df, pair_list) in enumerate([
            ("TCGA", tcga_sub, tcga_pairs),
            ("GTEx", gtex_sub, gtex_pairs),
        ]):
            ax = axes[i, j]

            if i >= len(pair_list):
                ax.axis("off")
                continue

            pair_rank = pair_list[i]
            sub = df[df["pair_rank"] == pair_rank].copy()

            draw_one_signed_pair_panel(
                ax=ax,
                sub=sub,
                source=source,
                axis_vmax=axis_vmax,
                color_vmax=color_vmax,
            )

            # Keep y-axis title only on the left column to reduce clutter.
            if j == 0:
                ax.set_ylabel("Gene-wise beta z-score", fontsize=8.6)
            else:
                ax.set_ylabel("")

    # Global title and column headers. Keep them outside axes to avoid overlaps.
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.988)
    fig.text(0.285, 0.930, "TCGA", ha="center", va="center", fontsize=12, fontweight="bold")
    fig.text(0.735, 0.930, "GTEx", ha="center", va="center", fontsize=12, fontweight="bold")

    # Global legend explaining the color rule. Actual group names are shown above each panel.
    global_handles = [
        Patch(facecolor=PAIR1_BAR_COLOR, edgecolor="none", linewidth=0.0, label="First project/tissue in pair"),
        Patch(facecolor=PAIR2_BAR_COLOR, edgecolor="none", linewidth=0.0, label="Second project/tissue in pair"),
    ]
    fig.legend(
        handles=global_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.036),
        ncol=2,
        frameon=False,
        fontsize=8.1,
        handlelength=1.2,
        columnspacing=1.5,
    )

    fig.text(
        0.50,
        0.014,
        "Positive beta z-scores extend upward and negative beta z-scores extend downward; slight color-strength variation indicates |beta z-score|.",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color="0.28",
    )

    fig.subplots_adjust(left=0.078, right=0.988, bottom=0.105, top=0.865)

    savefig(fig, out_prefix, dpi)
    plt.close(fig)

# ============================================================
# Group summary
# ============================================================

def export_group_summary(df: pd.DataFrame, source: str, out_dir: str) -> None:
    tmp = df.copy()
    tmp["is_pos"] = tmp["mean_beta"] > 0
    tmp["is_neg"] = tmp["mean_beta"] < 0

    summary = (
        tmp.groupby(["source", "group_label"], as_index=False)
        .agg(
            n_E_genes=("gene_label", "nunique"),
            mean_beta=("mean_beta", "mean"),
            median_beta=("mean_beta", "median"),
            mean_abs_beta=("mean_abs_beta", "mean"),
            median_abs_beta=("mean_abs_beta", "median"),
            max_abs_beta=("mean_abs_beta", "max"),
            n_pos=("is_pos", "sum"),
            n_neg=("is_neg", "sum"),
        )
    )

    summary["pos_fraction"] = summary["n_pos"] / summary["n_E_genes"]
    summary["neg_fraction"] = summary["n_neg"] / summary["n_E_genes"]

    summary = summary.sort_values(
        ["source", "mean_abs_beta", "group_label"],
        ascending=[True, False, True],
    )

    summary.to_csv(
        os.path.join(out_dir, f"{source}_group_beta_summary.tsv"),
        sep="\t",
        index=False,
    )


# ============================================================
# Source-level processing
# ============================================================

def process_source(
    df: pd.DataFrame,
    source: str,
    args: argparse.Namespace,
) -> Dict[str, object]:
    raw_mat = build_matrix(df, "mean_beta")

    mat_var, gene_stats, genes = select_top_variable_genes(
        mat=raw_mat,
        top_n=args.top_variable_genes,
        variable_metric=args.variable_metric,
        max_missing_fraction=args.max_missing_fraction,
    )

    zmat = gene_zscore_matrix(mat_var)
    corr = spearman_group_correlation(zmat)

    _, cluster_df, score_df = auto_cluster_similarity(
        sim=corr,
        max_clusters=args.auto_max_clusters,
        min_cluster_size=args.auto_min_cluster_size,
    )

    metric_name = f"gene_zscore_topvar{len(genes)}_spearman"

    corr.to_csv(
        os.path.join(args.out_dir, f"{source}_{metric_name}_matrix.tsv"),
        sep="\t",
    )

    zmat.to_csv(
        os.path.join(args.out_dir, f"{source}_gene_zscore_topvar{len(genes)}_input_matrix.tsv.gz"),
        sep="\t",
        compression="gzip",
    )

    gene_stats.to_csv(
        os.path.join(args.out_dir, f"{source}_selected_topvar{len(genes)}_gene_stats.tsv"),
        sep="\t",
        index=False,
    )

    cluster_df.to_csv(
        os.path.join(args.out_dir, f"{source}_auto_beta_pattern_clusters.tsv"),
        sep="\t",
        index=False,
    )

    score_df.to_csv(
        os.path.join(args.out_dir, f"{source}_auto_cluster_selection_scores.tsv"),
        sep="\t",
        index=False,
    )

    pair_all = export_similarity_tables(
        sim=corr,
        source=source,
        metric_name=metric_name,
        out_dir=args.out_dir,
    )

    selected_pairs = select_representative_pairs(
        pair_df=pair_all,
        top_n=args.top_pair_n,
        mode=args.pair_mode,
    )

    selected_pairs.to_csv(
        os.path.join(args.out_dir, f"{source}_selected_top{args.top_pair_n}_representative_pairs.tsv"),
        sep="\t",
        index=False,
    )

    driver_df, plot_df = build_pair_driver_tables(
        zmat=zmat,
        pair_df=selected_pairs,
        source=source,
        top_genes_per_pair=args.top_genes_per_pair,
    )

    driver_df.to_csv(
        os.path.join(args.out_dir, f"{source}_pair_specific_E_gene_drivers.tsv"),
        sep="\t",
        index=False,
    )

    plot_df.to_csv(
        os.path.join(args.out_dir, f"{source}_pair_specific_E_gene_driver_plot_data.tsv"),
        sep="\t",
        index=False,
    )

    return {
        "zmat": zmat,
        "corr": corr,
        "clusters": cluster_df,
        "cluster_scores": score_df,
        "selected_pairs": selected_pairs,
        "driver_df": driver_df,
        "plot_df": plot_df,
        "n_genes": len(genes),
    }


# ============================================================
# Main
# ============================================================

def main() -> None:
    args = parse_args()

    # Allow font family to be changed from command line while preserving editable text settings.
    matplotlib.rcParams.update({
        "font.family": args.font_family,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
    })

    ensure_dir(args.out_dir)

    print("[INFO] loading TCGA table...")
    tcga = load_source_table(args.tcga_all, "TCGA", args.group_col)

    print("[INFO] loading GTEx table...")
    gtex = load_source_table(args.gtex_all, "GTEx", args.group_col)

    tcga.to_csv(
        os.path.join(args.out_dir, "TCGA_loaded_group_gene_beta.tsv.gz"),
        sep="\t",
        index=False,
        compression="gzip",
    )

    gtex.to_csv(
        os.path.join(args.out_dir, "GTEx_loaded_group_gene_beta.tsv.gz"),
        sep="\t",
        index=False,
        compression="gzip",
    )

    export_group_summary(tcga, "TCGA", args.out_dir)
    export_group_summary(gtex, "GTEx", args.out_dir)

    print("[INFO] processing TCGA...")
    tcga_res = process_source(tcga, "TCGA", args)

    print("[INFO] processing GTEx...")
    gtex_res = process_source(gtex, "GTEx", args)

    selected_counts = {
        "TCGA": int(tcga_res["clusters"]["cluster_id"].nunique()),
        "GTEx": int(gtex_res["clusters"]["cluster_id"].nunique()),
    }
    expected_counts = {
        "TCGA": int(args.expected_tcga_clusters),
        "GTEx": int(args.expected_gtex_clusters),
    }
    for source, expected in expected_counts.items():
        if expected > 0 and selected_counts[source] != expected:
            raise RuntimeError(
                f"{source} silhouette selection returned {selected_counts[source]} modules; "
                f"the manuscript run expects {expected}. Check that the exact manuscript "
                "input table and clustering settings were supplied."
            )

    print("[INFO] plotting Fig1...")
    plot_correlation_heatmap(
        tcga_sim=tcga_res["corr"],
        gtex_sim=gtex_res["corr"],
        tcga_clusters=tcga_res["clusters"],
        gtex_clusters=gtex_res["clusters"],
        out_prefix=os.path.join(args.out_dir, "Fig1_auto_gene_zscore_spearman_beta_pattern_clusters"),
        dpi=args.dpi,
    )

    print("[INFO] plotting Fig2A positive pairs as vertical signed paired bar plots...")
    plot_signed_pair_type(
        tcga_plot_df=tcga_res["plot_df"],
        gtex_plot_df=gtex_res["plot_df"],
        pair_type="positive",
        title="Most similar project/tissue pairs and E-gene beta-zscore drivers",
        out_prefix=os.path.join(args.out_dir, "Fig2A_positive_pair_specific_E_gene_drivers_signed_bar"),
        dpi=args.dpi,
        zlim=args.zlim,
    )

    print("[INFO] plotting Fig2B negative pairs as vertical signed paired bar plots...")
    plot_signed_pair_type(
        tcga_plot_df=tcga_res["plot_df"],
        gtex_plot_df=gtex_res["plot_df"],
        pair_type="negative",
        title="Most divergent project/tissue pairs and E-gene beta-zscore drivers",
        out_prefix=os.path.join(args.out_dir, "Fig2B_negative_pair_specific_E_gene_drivers_signed_bar"),
        dpi=args.dpi,
        zlim=args.zlim,
    )

    with open(os.path.join(args.out_dir, "run_summary.txt"), "w") as f:
        f.write("Final automatic project/tissue beta module analysis with signed paired-bar pair-specific drivers\n")
        f.write(f"TCGA input: {args.tcga_all}\n")
        f.write(f"GTEx input: {args.gtex_all}\n")
        f.write(f"Group column: {args.group_col}\n")
        f.write(f"TCGA groups: {tcga['group_label'].nunique()}\n")
        f.write(f"GTEx groups: {gtex['group_label'].nunique()}\n")
        f.write(f"Top variable genes: {args.top_variable_genes}\n")
        f.write(f"Variable metric: {args.variable_metric}\n")
        f.write(f"Auto max clusters: {args.auto_max_clusters}\n")
        f.write(f"Auto min cluster size: {args.auto_min_cluster_size}\n")
        f.write(f"Expected TCGA clusters: {args.expected_tcga_clusters}\n")
        f.write(f"Expected GTEx clusters: {args.expected_gtex_clusters}\n")
        f.write(f"TCGA selected clusters: {tcga_res['clusters']['cluster_id'].nunique()}\n")
        f.write(f"GTEx selected clusters: {gtex_res['clusters']['cluster_id'].nunique()}\n")
        f.write(f"Pair mode: {args.pair_mode}\n")
        f.write(f"Top pairs: {args.top_pair_n}\n")
        f.write(f"Top genes per pair: {args.top_genes_per_pair}\n")
        f.write(f"Fig1 colormap: {FIG1_CMAP}\n")
        f.write(f"Fig2 group1 bar color: {PAIR1_BAR_COLOR}\n")
        f.write(f"Fig2 group2 bar color: {PAIR2_BAR_COLOR}\n")
        f.write("Fig2 direction: positive beta_z extends upward; negative beta_z extends downward; no Fig2 colorbar\n")
        f.write("Editable fonts: pdf.fonttype=42, ps.fonttype=42, svg.fonttype=none\n")
        f.write("\nMain figures:\n")
        f.write("  Fig1_auto_gene_zscore_spearman_beta_pattern_clusters.pdf/svg/png\n")
        f.write("  Fig2A_positive_pair_specific_E_gene_drivers_signed_bar.pdf/svg/png\n")
        f.write("  Fig2B_negative_pair_specific_E_gene_drivers_signed_bar.pdf/svg/png\n")

    print("=" * 100)
    print("[DONE] Final vertical signed paired-bar project/tissue beta module figures")
    print("Output directory:", args.out_dir)
    print()
    print("Main figures:")
    print("  Fig1_auto_gene_zscore_spearman_beta_pattern_clusters.pdf/svg/png")
    print("  Fig2A_positive_pair_specific_E_gene_drivers_signed_bar.pdf/svg/png")
    print("  Fig2B_negative_pair_specific_E_gene_drivers_signed_bar.pdf/svg/png")
    print()
    print("Key tables:")
    print("  TCGA_selected_top*_representative_pairs.tsv")
    print("  GTEx_selected_top*_representative_pairs.tsv")
    print("  TCGA_pair_specific_E_gene_drivers.tsv")
    print("  GTEx_pair_specific_E_gene_drivers.tsv")
    print()
    print("Note: SVG text should be directly editable in Illustrator.")
    print("=" * 100)


if __name__ == "__main__":
    main()
