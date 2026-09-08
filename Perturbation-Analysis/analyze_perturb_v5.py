#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import copy
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D

# =========================================================
# Global style
# =========================================================
mpl.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 400,
    "font.size": 11,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.linewidth": 1.0,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

MODE_ORDER = ["knockout", "mean", "znegone"]
MODE_LABEL = {
    "knockout": "Knockout",
    "mean": "Set-to-mean",
    "znegone": "-1 SD",
}
MODE_SHORT = {
    "knockout": "KO",
    "mean": "Mean",
    "znegone": "-1 SD",
}

# colors for perturbation modes in fig01 A/B/C
MODE_COLOR = {
    "knockout": "#C44E52",
    "mean": "#4C72B0",
    "znegone": "#55A868",
}

GENE_ORDER = ["ADAR", "ADARB1", "ADARB2"]

# colors for ADAR family in fig01 D/E/F and bar charts
# intentionally different from MODE_COLOR
GENE_COLOR = {
    "ADAR": "#5E3C99",    # deep purple
    "ADARB1": "#B15928",  # burnt orange / brown
    "ADARB2": "#1B9E77",  # deep teal
}

SUPP_GENE_COLOR = {
    "ADAR": "#7AA6C2",
    "ADARB1": "#D89C7A",
    "ADARB2": "#8FB996",
}

SEQ_CMAP = mpl.cm.get_cmap("YlGnBu")
DIV_CMAP = mpl.cm.get_cmap("RdBu_r")

SUPP_OVERLAP_CMAP = LinearSegmentedColormap.from_list(
    "supp_overlap",
    ["#F7FBFF", "#D6EAF8", "#92C5DE", "#4393C3", "#2166AC"],
    N=256
)

GREY_DIVERGING = LinearSegmentedColormap.from_list(
    "grey_diverging",
    ["#2166AC", "#D9D9D9", "#B2182B"],
    N=256
)


# =========================================================
# basic utilities
# =========================================================
def ensure_dir(d):
    os.makedirs(d, exist_ok=True)


def read_tsv(fp):
    return pd.read_csv(fp, sep="\t", compression="infer")


def savefig_both(fig, out_base):
    fig.savefig(out_base + ".png", bbox_inches="tight")
    fig.savefig(out_base + ".pdf", bbox_inches="tight")
    plt.close(fig)


def add_panel_label(ax, label):
    ax.text(
        -0.14, 1.08, label,
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold",
        va="top",
        ha="left"
    )


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def set_ticklabel_bold(ax, xsize=11, ysize=11):
    for lab in ax.get_xticklabels():
        lab.set_fontweight("bold")
        lab.set_fontsize(xsize)
    for lab in ax.get_yticklabels():
        lab.set_fontweight("bold")
        lab.set_fontsize(ysize)


def safe_corr(x, y):
    x = pd.to_numeric(pd.Series(x), errors="coerce")
    y = pd.to_numeric(pd.Series(y), errors="coerce")
    mask = x.notna() & y.notna()
    if mask.sum() < 3:
        return np.nan
    xv = x[mask].values.astype(float)
    yv = y[mask].values.astype(float)
    if np.std(xv) == 0 or np.std(yv) == 0:
        return np.nan
    return float(np.corrcoef(xv, yv)[0, 1])


def sample_values(x, max_n=8000, seed=42):
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna().values
    if len(x) <= max_n:
        return x
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=max_n, replace=False)
    return x[idx]


def robust_signed_vmax(arr, q=0.98):
    x = np.asarray(arr, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 1.0
    vmax = np.quantile(np.abs(x), q)
    return max(vmax, 1e-12)


def robust_positive_vmax(arr, q=0.98):
    x = np.asarray(arr, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 1.0
    vmax = np.quantile(x, q)
    return max(vmax, 1e-12)


def stable_flag_df(df):
    out = df.copy()
    out["stable_flag"] = ((out["n_supported"] == 3) & (out["sign_consistent"] == 1)).astype(int)
    return out


def sci_float(v):
    if pd.isna(v):
        return "NA"
    v = float(v)
    if abs(v) >= 1000:
        return f"{v:.0f}"
    if abs(v) >= 1:
        return f"{v:.2f}"
    if abs(v) >= 1e-2:
        return f"{v:.3f}"
    return f"{v:.2e}"


def annotate_text(ax, x, y, text, color="black", size=11, weight="bold"):
    ax.text(
        x, y, text,
        ha="center", va="center",
        color=color,
        fontsize=size,
        fontweight=weight
    )


def choose_text_color_from_bg(val, cmap=None, norm=None, threshold=0.45):
    if cmap is None or norm is None or not np.isfinite(val):
        return "black"
    rgba = cmap(norm(val))
    r, g, b = rgba[:3]
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if luminance < threshold else "black"


# =========================================================
# data loading
# =========================================================
def load_level(root, level, metric):
    base = os.path.join(root, "merged", level)
    site_long = read_tsv(os.path.join(base, f"{metric}.{level}.site.long.tsv.gz"))
    site_summary = read_tsv(os.path.join(base, f"{metric}.{level}.site.summary.tsv.gz"))
    gene_long = read_tsv(os.path.join(base, f"{metric}.{level}.gene.long.tsv.gz"))
    gene_summary = read_tsv(os.path.join(base, f"{metric}.{level}.gene.summary.tsv.gz"))
    return site_long, site_summary, gene_long, gene_summary


# =========================================================
# table export
# =========================================================
def export_top_tables(site_summary, gene_summary, out_dir, prefix):
    ensure_dir(out_dir)

    ss = stable_flag_df(site_summary)
    for gene in sorted(ss["gene_name"].dropna().astype(str).unique()):
        sub = ss.loc[ss["gene_name"].astype(str) == gene].copy()
        sub = sub.sort_values(
            ["stable_flag", "priority_score_v2", "mean_abs_beta", "best_rank"],
            ascending=[False, False, False, True]
        )
        sub.head(200).to_csv(
            os.path.join(out_dir, f"{prefix}.top200.{gene}.site_summary.tsv"),
            sep="\t", index=False
        )

    gg = gene_summary.copy()
    gg = gg.sort_values(
        ["effect_score_v2", "mean_abs_delta_global_mean_over_modes", "frac_changed_global_mean_over_modes"],
        ascending=[False, False, False]
    )
    gg.to_csv(os.path.join(out_dir, f"{prefix}.gene_summary.sorted.tsv"), sep="\t", index=False)


# =========================================================
# matrix builders
# =========================================================
def gene_effect_matrix(gene_summary, value_col, top_groups=None):
    mat = gene_summary.pivot(index="group_name", columns="gene_name", values=value_col).fillna(0.0)
    mat = mat.reindex(columns=[g for g in GENE_ORDER if g in mat.columns])
    if top_groups is not None and mat.shape[0] > top_groups:
        keep = mat.mean(axis=1).sort_values(ascending=False).head(top_groups).index.tolist()
        mat = mat.loc[keep]
    return mat


def add_mean_abs_beta_from_modes(df):
    out = df.copy()
    beta_cols = ["beta_knockout", "beta_mean", "beta_znegone"]
    arr = out[beta_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    out["mean_abs_beta_rank"] = np.nanmean(np.abs(arr), axis=1)
    return out


def get_top_site_pairs_by_mean_abs_beta(site_summary_all, regulator_gene, topn=18):
    """
    Site-level ranking in ALL group.
    Sorting:
      1) mean_abs_beta_rank = mean(|beta_knockout|, |beta_mean|, |beta_znegone|)
      2) best_rank ascending
    Prefer rows with all 3 modes available.
    """
    ss = site_summary_all.loc[
        (site_summary_all["group_name"].astype(str) == "ALL") &
        (site_summary_all["gene_name"].astype(str) == regulator_gene)
    ].copy()

    if len(ss) == 0:
        return ss

    ss = add_mean_abs_beta_from_modes(ss)

    complete_mask = (
        pd.to_numeric(ss["beta_knockout"], errors="coerce").notna() &
        pd.to_numeric(ss["beta_mean"], errors="coerce").notna() &
        pd.to_numeric(ss["beta_znegone"], errors="coerce").notna()
    )
    if complete_mask.sum() > 0:
        ss = ss.loc[complete_mask].copy()

    ss = ss.sort_values(
        ["mean_abs_beta_rank", "best_rank", "target_gene", "target_site"],
        ascending=[False, True, True, True]
    ).reset_index(drop=True)

    return ss.head(topn).copy()


def summarize_target_gene_by_mean_abs_beta(site_summary_all, regulator_gene):
    """
    Gene-level summary in ALL group.
    For each target_gene:
      beta_mode = mean(beta_mode across sites)
      mean_abs_beta_rank = mean(|beta_knockout|, |beta_mean|, |beta_znegone|)
    """
    ss = site_summary_all.loc[
        (site_summary_all["group_name"].astype(str) == "ALL") &
        (site_summary_all["gene_name"].astype(str) == regulator_gene)
    ].copy()

    if len(ss) == 0:
        return pd.DataFrame()

    ss["target_gene"] = ss["target_gene"].astype(str)
    ss = ss.loc[ss["target_gene"].notna() & (ss["target_gene"].str.strip() != "")].copy()

    agg = (
        ss.groupby(["gene_name", "target_gene"], as_index=False)
        .agg(
            beta_knockout=("beta_knockout", "mean"),
            beta_mean=("beta_mean", "mean"),
            beta_znegone=("beta_znegone", "mean"),
            n_sites=("target_site", "nunique"),
            mean_site_mean_abs_beta=("mean_abs_beta", "mean"),
        )
    )

    agg = add_mean_abs_beta_from_modes(agg)
    agg = agg.sort_values(
        ["mean_abs_beta_rank", "n_sites", "target_gene"],
        ascending=[False, False, True]
    ).reset_index(drop=True)

    return agg


# =========================================================
# generic heatmap drawer
# =========================================================
def draw_heatmap(
    ax,
    mat_df,
    title="",
    cmap=None,
    vmin=None,
    vmax=None,
    norm=None,
    edgecolor="white",
    linewidth=1.2,
    annotate=False,
    fmt_func=None,
    text_size=11,
    xrotation=0,
    tick_x_size=11,
    tick_y_size=11,
    panel_label=None,
    annot_color="black",
    annotate_na=False,
    na_color="#E6E6E6",
):
    arr = mat_df.values.astype(float)
    arr_plot = np.ma.masked_invalid(arr)

    if cmap is None:
        cmap_obj = copy.copy(mpl.cm.get_cmap("viridis"))
    else:
        cmap_obj = copy.copy(cmap)
    cmap_obj.set_bad(color=na_color)

    if norm is None:
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            used_vmin, used_vmax = 0.0, 1.0
        else:
            used_vmin = np.nanmin(finite) if vmin is None else vmin
            used_vmax = np.nanmax(finite) if vmax is None else vmax
            if used_vmin == used_vmax:
                used_vmax = used_vmin + 1e-12
        im = ax.imshow(
            arr_plot,
            aspect="auto",
            interpolation="nearest",
            cmap=cmap_obj,
            vmin=used_vmin,
            vmax=used_vmax
        )
        used_norm = mpl.colors.Normalize(vmin=used_vmin, vmax=used_vmax)
    else:
        im = ax.imshow(arr_plot, aspect="auto", interpolation="nearest", cmap=cmap_obj, norm=norm)
        used_norm = norm

    ax.set_xticks(np.arange(mat_df.shape[1]))
    ax.set_xticklabels(mat_df.columns.tolist(), rotation=xrotation, ha="center")
    ax.set_yticks(np.arange(mat_df.shape[0]))
    ax.set_yticklabels(mat_df.index.tolist())

    set_ticklabel_bold(ax, xsize=tick_x_size, ysize=tick_y_size)
    ax.set_title(title, pad=10, fontweight="bold")

    ax.set_xticks(np.arange(-0.5, mat_df.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, mat_df.shape[0], 1), minor=True)
    ax.grid(which="minor", color=edgecolor, linestyle="-", linewidth=linewidth)
    ax.tick_params(which="minor", bottom=False, left=False)

    if annotate:
        for i in range(mat_df.shape[0]):
            for j in range(mat_df.shape[1]):
                val = arr[i, j]

                if not np.isfinite(val):
                    if annotate_na:
                        annotate_text(ax, j, i, "NA", color="black", size=text_size, weight="bold")
                    continue

                txt = fmt_func(val) if fmt_func is not None else f"{val:.2e}"

                if annot_color == "auto":
                    tcolor = choose_text_color_from_bg(val, cmap=cmap_obj, norm=used_norm, threshold=0.45)
                else:
                    tcolor = annot_color

                annotate_text(ax, j, i, txt, color=tcolor, size=text_size, weight="bold")

    if panel_label is not None:
        add_panel_label(ax, panel_label)

    return im


# =========================================================
# Figure 01
# =========================================================
def make_fig01_all_overview(site_long_all, site_summary_all, gene_long_all, out_dir):
    sub_gene = gene_long_all.loc[gene_long_all["group_name"].astype(str) == "ALL"].copy()

    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], wspace=0.35, hspace=0.42)

    # A
    axA = fig.add_subplot(gs[0, 0])
    plot_df = (
        sub_gene.groupby(["gene_name", "perturb_mode"], as_index=False)["mean_abs_delta_global"]
        .mean()
    )
    pivot = plot_df.pivot(index="gene_name", columns="perturb_mode", values="mean_abs_delta_global")
    pivot = pivot.reindex(index=GENE_ORDER, columns=MODE_ORDER)

    xs = np.arange(len(GENE_ORDER))
    width = 0.23
    for i, mode in enumerate(MODE_ORDER):
        axA.bar(
            xs + (i - 1) * width,
            pivot[mode].values.astype(float),
            width=width,
            color=MODE_COLOR[mode],
            edgecolor="black",
            linewidth=0.8,
            label=MODE_LABEL[mode]
        )
    axA.set_xticks(xs)
    axA.set_xticklabels(GENE_ORDER)
    set_ticklabel_bold(axA, 12, 12)
    axA.set_ylabel("Mean absolute delta", fontweight="bold")
    axA.set_title("Global perturbation magnitude", fontweight="bold")
    axA.legend(loc="upper right")
    despine(axA)
    add_panel_label(axA, "A")

    # B
    axB = fig.add_subplot(gs[0, 1])
    plot_df = (
        sub_gene.groupby(["gene_name", "perturb_mode"], as_index=False)["frac_changed_global"]
        .mean()
    )
    pivot = plot_df.pivot(index="gene_name", columns="perturb_mode", values="frac_changed_global")
    pivot = pivot.reindex(index=GENE_ORDER, columns=MODE_ORDER)

    for i, mode in enumerate(MODE_ORDER):
        axB.bar(
            xs + (i - 1) * width,
            pivot[mode].values.astype(float),
            width=width,
            color=MODE_COLOR[mode],
            edgecolor="black",
            linewidth=0.8,
            label=MODE_LABEL[mode]
        )
    axB.set_xticks(xs)
    axB.set_xticklabels(GENE_ORDER)
    set_ticklabel_bold(axB, 12, 12)
    axB.set_ylim(0, 1.0)
    axB.set_ylabel("Fraction changed", fontweight="bold")
    axB.set_title("Global fraction of affected predictions", fontweight="bold")
    axB.legend(loc="upper right")
    despine(axB)
    add_panel_label(axB, "B")

    # C
    axC = fig.add_subplot(gs[0, 2])
    positions = []
    data = []
    colors = []
    tick_labels = []
    group_centers = {}
    pos = 1.0

    sub_site = site_long_all.loc[site_long_all["group_name"].astype(str) == "ALL"].copy()

    for gene in GENE_ORDER:
        gene_positions = []
        for mode in MODE_ORDER:
            vals = sub_site.loc[
                (sub_site["gene_name"].astype(str) == gene) &
                (sub_site["perturb_mode"].astype(str) == mode),
                "abs_beta"
            ]
            vals = sample_values(vals, max_n=8000, seed=42)
            vals = vals[np.isfinite(vals)]
            vals = np.log10(vals + 1e-12)
            if len(vals) == 0:
                continue
            data.append(vals)
            positions.append(pos)
            gene_positions.append(pos)
            colors.append(MODE_COLOR[mode])
            tick_labels.append(MODE_SHORT[mode])
            pos += 1.0
        group_centers[gene] = np.mean(gene_positions)
        pos += 0.5

    bp = axC.boxplot(
        data,
        positions=positions,
        widths=0.72,
        showfliers=False,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=1.2),
        whiskerprops=dict(color="black", linewidth=0.9),
        capprops=dict(color="black", linewidth=0.9),
        boxprops=dict(edgecolor="black", linewidth=0.9),
    )
    for patch, fc in zip(bp["boxes"], colors):
        patch.set_facecolor(fc)
        patch.set_alpha(0.85)

    axC.set_xticks(positions)
    axC.set_xticklabels(tick_labels, rotation=0, ha="center")
    set_ticklabel_bold(axC, 10, 12)
    axC.set_ylabel(r"$\log_{10}(|\beta|)$", fontweight="bold")
    axC.set_title("Distribution of effect magnitude", fontweight="bold")

    for gene, center in group_centers.items():
        axC.text(
            center, -0.12, gene,
            transform=axC.get_xaxis_transform(),
            ha="center", va="top",
            fontsize=11, fontweight="bold"
        )

    despine(axC)
    add_panel_label(axC, "C")

    # D/E/F
    pairs = [
        ("beta_knockout", "beta_mean", "Knockout vs set-to-mean", "D"),
        ("beta_knockout", "beta_znegone", "Knockout vs -1 SD", "E"),
        ("beta_mean", "beta_znegone", "Set-to-mean vs -1 SD", "F"),
    ]

    sub = site_summary_all.loc[site_summary_all["group_name"].astype(str) == "ALL"].copy()

    for k, (xcol, ycol, ttl, plab) in enumerate(pairs):
        ax = fig.add_subplot(gs[1, k])
        lines = []

        all_x = []
        all_y = []

        for gene in GENE_ORDER:
            ss = sub.loc[sub["gene_name"].astype(str) == gene].copy()
            xv = pd.to_numeric(ss[xcol], errors="coerce")
            yv = pd.to_numeric(ss[ycol], errors="coerce")
            mask = xv.notna() & yv.notna()
            if mask.sum() == 0:
                continue

            x = xv[mask].values.astype(float)
            y = yv[mask].values.astype(float)
            all_x.append(x)
            all_y.append(y)

            ax.scatter(
                x, y,
                s=28,
                alpha=0.78,
                color=GENE_COLOR[gene],
                edgecolors="white",
                linewidths=0.22,
                rasterized=True,
                label=gene
            )

            lines.append(f"{gene}: r={safe_corr(x, y):.3f}")

        if len(all_x) > 0:
            xcat = np.concatenate(all_x)
            ycat = np.concatenate(all_y)
            lim = np.nanmax(np.abs(np.concatenate([xcat, ycat])))
            lim = max(lim * 1.08, 1e-6)

            ax.plot([-lim, lim], [-lim, lim], linestyle="--", linewidth=1.0, color="0.35")
            ax.axhline(0, linewidth=0.9, color="0.75")
            ax.axvline(0, linewidth=0.9, color="0.75")
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)

        ax.set_xlabel(xcol, fontweight="bold")
        ax.set_ylabel(ycol, fontweight="bold")
        ax.set_title(ttl, fontweight="bold")
        set_ticklabel_bold(ax, 11, 11)
        despine(ax)
        add_panel_label(ax, plab)

        ax.text(
            0.03, 0.97, "\n".join(lines),
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=11,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="0.75")
        )

        legend_handles = [
            Line2D(
                [0], [0],
                marker="o",
                color="none",
                label=gene,
                markerfacecolor=GENE_COLOR[gene],
                markeredgecolor="white",
                markeredgewidth=0.5,
                markersize=8
            )
            for gene in GENE_ORDER
        ]
        ax.legend(
            handles=legend_handles,
            title="Regulator",
            loc="lower right",
            frameon=False,
            fontsize=10,
            title_fontsize=10
        )

    fig.suptitle("Perturbation overview across all samples", fontsize=20, fontweight="bold", y=1.02)
    savefig_both(fig, os.path.join(out_dir, "fig01_all_overview"))


# =========================================================
# Figure 02: site-level + gene-level heatmaps
# Sorting by mean absolute beta across 3 modes
# =========================================================
def make_fig02_site_and_gene_heatmaps(site_summary_all, out_dir, table_dir, topn_site=18, topn_gene=15):
    ensure_dir(out_dir)
    ensure_dir(table_dir)

    fixed_vmax = 0.00150
    norm = TwoSlopeNorm(vmin=-fixed_vmax, vcenter=0.0, vmax=fixed_vmax)

    for idx, gene in enumerate(GENE_ORDER):
        # ---------------- site-level ----------------
        site_df = get_top_site_pairs_by_mean_abs_beta(site_summary_all, regulator_gene=gene, topn=topn_site)
        site_df.to_csv(
            os.path.join(table_dir, f"fig02_site_rank.{gene}.tsv"),
            sep="\t", index=False
        )

        mat_site = site_df[["beta_knockout", "beta_mean", "beta_znegone"]].copy()
        mat_site.columns = [MODE_LABEL[m] for m in MODE_ORDER]
        mat_site.index = site_df["target_gene"].astype(str) + "|" + site_df["target_site"].astype(str)

        fig_s, ax_s = plt.subplots(figsize=(9.8, 11.4))
        im_s = draw_heatmap(
            ax=ax_s,
            mat_df=mat_site,
            title=f"{gene} — site level",
            cmap=DIV_CMAP,
            norm=norm,
            edgecolor="black",
            linewidth=1.35,
            annotate=True,
            fmt_func=lambda v: f"{v:.2e}",
            text_size=12,
            xrotation=0,
            tick_x_size=12,
            tick_y_size=15,
            panel_label=chr(ord("A") + idx),
            annot_color="black",
            annotate_na=False,
            na_color="#E6E6E6",
        )

        cbar_s = fig_s.colorbar(
            im_s,
            ax=ax_s,
            orientation="horizontal",
            fraction=0.055,
            pad=0.09,
            aspect=90
        )
        cbar_s.set_label("Beta (signed perturbation effect)", fontsize=13, fontweight="bold")
        cbar_s.ax.tick_params(labelsize=11)
        cbar_s.set_ticks(np.linspace(-0.0015, 0.0015, 7))

        fig_s.suptitle(
            f"Top site-level pairs ranked by mean |beta|: {gene}",
            fontsize=18,
            fontweight="bold",
            y=1.02
        )
        savefig_both(fig_s, os.path.join(out_dir, f"fig02{chr(ord('A') + idx)}_{gene}_site_heatmap"))

        # ---------------- gene-level ----------------
        gene_df = summarize_target_gene_by_mean_abs_beta(site_summary_all, regulator_gene=gene)
        gene_df = gene_df.head(topn_gene).copy()
        gene_df.to_csv(
            os.path.join(table_dir, f"fig02_gene_rank.{gene}.tsv"),
            sep="\t", index=False
        )

        mat_gene = gene_df[["beta_knockout", "beta_mean", "beta_znegone"]].copy()
        mat_gene.columns = [MODE_LABEL[m] for m in MODE_ORDER]
        mat_gene.index = gene_df["target_gene"].astype(str)

        fig_g, ax_g = plt.subplots(figsize=(8.8, 9.8))
        im_g = draw_heatmap(
            ax=ax_g,
            mat_df=mat_gene,
            title=f"{gene} — gene level",
            cmap=DIV_CMAP,
            norm=norm,
            edgecolor="black",
            linewidth=1.35,
            annotate=True,
            fmt_func=lambda v: f"{v:.2e}",
            text_size=12,
            xrotation=0,
            tick_x_size=12,
            tick_y_size=14,
            panel_label=chr(ord("D") + idx),
            annot_color="black",
            annotate_na=False,
            na_color="#E6E6E6",
        )

        cbar_g = fig_g.colorbar(
            im_g,
            ax=ax_g,
            orientation="horizontal",
            fraction=0.060,
            pad=0.10,
            aspect=90
        )
        cbar_g.set_label("Beta (signed perturbation effect)", fontsize=13, fontweight="bold")
        cbar_g.ax.tick_params(labelsize=11)
        cbar_g.set_ticks(np.linspace(-0.0015, 0.0015, 7))

        fig_g.suptitle(
            f"Top target genes ranked by mean |beta|: {gene}",
            fontsize=18,
            fontweight="bold",
            y=1.02
        )
        savefig_both(fig_g, os.path.join(out_dir, f"fig02{chr(ord('D') + idx)}_{gene}_gene_heatmap"))


# =========================================================
# Figure 03: keep only magnitude heatmaps, remove paircount
# =========================================================
def make_fig03_magnitude_only(gene_summary_source, gene_summary_project, out_dir, project_top_groups=24):
    matA = gene_effect_matrix(
        gene_summary_source,
        "mean_abs_delta_global_mean_over_modes",
        top_groups=None
    )
    matC = gene_effect_matrix(
        gene_summary_project,
        "mean_abs_delta_global_mean_over_modes",
        top_groups=project_top_groups
    )

    mag_vals = np.concatenate([matA.values.ravel(), matC.values.ravel()])
    mag_vmax = robust_positive_vmax(mag_vals, q=0.98)

    # fig03A
    figA, axA = plt.subplots(figsize=(10.8, 8.6))
    imA = draw_heatmap(
        ax=axA,
        mat_df=matA,
        title="Source-level perturbation magnitude",
        cmap=SEQ_CMAP,
        vmin=0,
        vmax=mag_vmax,
        edgecolor="white",
        linewidth=1.2,
        annotate=True,
        fmt_func=lambda v: sci_float(v),
        text_size=12,
        xrotation=0,
        tick_x_size=12,
        tick_y_size=12,
        panel_label="A",
        annot_color="black",
        annotate_na=False,
        na_color="#E6E6E6",
    )
    cbarA = figA.colorbar(imA, ax=axA, fraction=0.03, pad=0.03)
    cbarA.set_label("Mean absolute delta", fontsize=12, fontweight="bold")
    cbarA.ax.tick_params(labelsize=10)
    savefig_both(figA, os.path.join(out_dir, "fig03A_source_magnitude"))

    # fig03C
    figC, axC = plt.subplots(figsize=(10.8, 14.2))
    imC = draw_heatmap(
        ax=axC,
        mat_df=matC,
        title=f"Top {project_top_groups} projects by perturbation magnitude",
        cmap=SEQ_CMAP,
        vmin=0,
        vmax=mag_vmax,
        edgecolor="white",
        linewidth=1.2,
        annotate=True,
        fmt_func=lambda v: sci_float(v),
        text_size=13,
        xrotation=0,
        tick_x_size=12,
        tick_y_size=10,
        panel_label="C",
        annot_color="black",
        annotate_na=False,
        na_color="#E6E6E6",
    )
    cbarC = figC.colorbar(imC, ax=axC, fraction=0.03, pad=0.03)
    cbarC.set_label("Mean absolute delta", fontsize=12, fontweight="bold")
    cbarC.ax.tick_params(labelsize=10)
    savefig_both(figC, os.path.join(out_dir, "fig03C_project_magnitude"))


# =========================================================
# Supplementary figure S01: remove paircount panel
# A/B/C = Jaccard
# D/E/F = heterogeneity
# =========================================================
def make_figS01_combined(site_long_all, site_summary_project, out_dir, topk=50, hetero_topn=18):
    fig = plt.figure(figsize=(20, 13))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.08], wspace=0.50, hspace=0.46)

    # top row: Jaccard x3
    sub = site_long_all.loc[site_long_all["group_name"].astype(str) == "ALL"].copy()
    jaccard_axes = []
    first_im = None

    for i, gene in enumerate(GENE_ORDER):
        ax = fig.add_subplot(gs[0, i])
        jaccard_axes.append(ax)

        gg = sub.loc[sub["gene_name"].astype(str) == gene].copy()
        mode_sets = {}
        for mode in MODE_ORDER:
            ss = gg.loc[gg["perturb_mode"].astype(str) == mode].copy()
            ss = ss.sort_values("abs_beta", ascending=False).head(topk)
            mode_sets[mode] = set(ss["target_site"].astype(str).tolist())

        mat = np.zeros((3, 3), dtype=float)
        for r, m1 in enumerate(MODE_ORDER):
            for c, m2 in enumerate(MODE_ORDER):
                a = mode_sets[m1]
                b = mode_sets[m2]
                inter = len(a & b)
                union = len(a | b)
                mat[r, c] = inter / union if union > 0 else np.nan

        mat_df = pd.DataFrame(
            mat,
            index=[MODE_LABEL[m] for m in MODE_ORDER],
            columns=[MODE_LABEL[m] for m in MODE_ORDER]
        )

        im = draw_heatmap(
            ax=ax,
            mat_df=mat_df,
            title=gene,
            cmap=SUPP_OVERLAP_CMAP,
            vmin=0,
            vmax=1,
            edgecolor="black",
            linewidth=1.2,
            annotate=True,
            fmt_func=lambda v: f"{v:.2f}",
            text_size=13,
            xrotation=45,
            tick_x_size=12,
            tick_y_size=12,
            panel_label=chr(ord("A") + i),
            annot_color="black",
            annotate_na=False,
            na_color="#E6E6E6",
        )
        if first_im is None:
            first_im = im

    cbar = fig.colorbar(first_im, ax=jaccard_axes, fraction=0.035, pad=0.03)
    cbar.set_label("Jaccard overlap", fontsize=12, fontweight="bold")
    cbar.ax.tick_params(labelsize=10)

    # bottom row: heterogeneity x3
    agg = (
        site_summary_project.groupby(["gene_name", "target_site", "target_gene"], as_index=False)
        .agg(
            n_groups=("group_name", "nunique"),
            mean_beta_min=("mean_beta", "min"),
            mean_beta_max=("mean_beta", "max"),
            mean_abs_beta_mean=("mean_abs_beta", "mean"),
        )
    )
    agg["beta_range_across_groups"] = agg["mean_beta_max"] - agg["mean_beta_min"]
    agg["pair"] = agg["target_gene"].astype(str) + "|" + agg["target_site"].astype(str)

    for i, gene in enumerate(GENE_ORDER):
        ax = fig.add_subplot(gs[1, i])
        subg = agg.loc[agg["gene_name"].astype(str) == gene].copy()
        subg = subg.sort_values(
            ["beta_range_across_groups", "mean_abs_beta_mean"],
            ascending=[False, False]
        ).head(hetero_topn)

        bar_color = SUPP_GENE_COLOR[gene]
        bars = ax.barh(
            subg["pair"].astype(str),
            subg["beta_range_across_groups"].values,
            color=bar_color,
            edgecolor="black",
            linewidth=0.8
        )

        xmax = float(np.nanmax(subg["beta_range_across_groups"].values)) if len(subg) else 1.0
        xpad = xmax * 0.02 if xmax > 0 else 0.01

        for bar, vv in zip(bars, subg["beta_range_across_groups"].values):
            yy = bar.get_y() + bar.get_height() / 2.0
            ax.text(
                vv + xpad,
                yy,
                f"{vv:.2e}",
                va="center",
                ha="left",
                fontsize=9.5,
                fontweight="bold",
                color="black"
            )

        ax.invert_yaxis()
        ax.set_xlabel("Beta range across groups", fontweight="bold")
        ax.set_title(gene, fontweight="bold")
        set_ticklabel_bold(ax, 11, 11)
        despine(ax)
        add_panel_label(ax, chr(ord("D") + i))

    fig.suptitle(
        "Supplementary summary: mode overlap and cross-project heterogeneity",
        fontsize=20,
        fontweight="bold",
        y=1.02
    )
    savefig_both(fig, os.path.join(out_dir, "figS01_mode_overlap_and_heterogeneity"))


# =========================================================
# Figure S04: keep only magnitude heatmap
# =========================================================
def make_figS04_magnitude_only(gene_summary_source_project, out_dir, top_groups=24):
    matA = gene_effect_matrix(
        gene_summary_source_project,
        "mean_abs_delta_global_mean_over_modes",
        top_groups=top_groups
    )

    mag_vmax = robust_positive_vmax(matA.values, q=0.98)

    figA, axA = plt.subplots(figsize=(16, 10))
    imA = draw_heatmap(
        ax=axA,
        mat_df=matA,
        title=f"Top {top_groups} source-project groups by perturbation magnitude",
        cmap=SEQ_CMAP,
        vmin=0,
        vmax=mag_vmax,
        edgecolor="black",
        linewidth=1.0,
        annotate=True,
        fmt_func=lambda v: sci_float(v),
        text_size=10,
        xrotation=0,
        tick_x_size=12,
        tick_y_size=10,
        panel_label="A",
        annot_color="black",
        annotate_na=False,
        na_color="#E6E6E6",
    )
    cbarA = figA.colorbar(imA, ax=axA, fraction=0.025, pad=0.03)
    cbarA.set_label("Mean absolute delta", fontsize=12, fontweight="bold")
    cbarA.ax.tick_params(labelsize=10)
    savefig_both(figA, os.path.join(out_dir, "figS04A_source_project_magnitude"))


# =========================================================
# main
# =========================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="perturbation root")
    ap.add_argument("--metric", default="ratio", choices=["ratio", "logit"])
    ap.add_argument("--levels", default="all,source,project,source_project",
                    help="comma-separated levels")
    ap.add_argument("--top_site_pairs", type=int, default=18)
    ap.add_argument("--top_target_genes", type=int, default=15)
    ap.add_argument("--project_top_groups", type=int, default=24)
    ap.add_argument("--source_project_top_groups", type=int, default=24)
    ap.add_argument("--jaccard_topk", type=int, default=50)
    ap.add_argument("--heterogeneity_topn", type=int, default=18)
    args = ap.parse_args()

    levels = [x.strip() for x in args.levels.split(",") if x.strip() != ""]

    out_root = os.path.join(args.root, "analysis", f"{args.metric}_v12")
    fig_dir = os.path.join(out_root, "figures")
    tab_dir = os.path.join(out_root, "tables")
    ensure_dir(out_root)
    ensure_dir(fig_dir)
    ensure_dir(tab_dir)

    data = {}
    for lv in levels:
        data[lv] = load_level(args.root, lv, args.metric)

    for lv in levels:
        site_long, site_summary, gene_long, gene_summary = data[lv]
        out_tab_lv = os.path.join(tab_dir, lv)
        ensure_dir(out_tab_lv)
        export_top_tables(
            site_summary=site_summary,
            gene_summary=gene_summary,
            out_dir=out_tab_lv,
            prefix=f"{args.metric}.{lv}"
        )

    if "all" in data:
        site_long_all, site_summary_all, gene_long_all, gene_summary_all = data["all"]
        make_fig01_all_overview(site_long_all, site_summary_all, gene_long_all, fig_dir)
        make_fig02_site_and_gene_heatmaps(
            site_summary_all=site_summary_all,
            out_dir=fig_dir,
            table_dir=os.path.join(tab_dir, "fig02_rankings"),
            topn_site=args.top_site_pairs,
            topn_gene=args.top_target_genes
        )

    if "source" in data and "project" in data:
        site_long_source, site_summary_source, gene_long_source, gene_summary_source = data["source"]
        site_long_project, site_summary_project, gene_long_project, gene_summary_project = data["project"]

        make_fig03_magnitude_only(
            gene_summary_source=gene_summary_source,
            gene_summary_project=gene_summary_project,
            out_dir=fig_dir,
            project_top_groups=args.project_top_groups
        )

        if "all" in data:
            make_figS01_combined(
                site_long_all=site_long_all,
                site_summary_project=site_summary_project,
                out_dir=fig_dir,
                topk=args.jaccard_topk,
                hetero_topn=args.heterogeneity_topn
            )

    if "source_project" in data:
        site_long_sp, site_summary_sp, gene_long_sp, gene_summary_sp = data["source_project"]
        make_figS04_magnitude_only(
            gene_summary_source_project=gene_summary_sp,
            out_dir=fig_dir,
            top_groups=args.source_project_top_groups
        )

    print("[DONE] updated SCI-style perturbation figures finished.")
    print("Figure dir:", fig_dir)
    print("Table dir :", tab_dir)


if __name__ == "__main__":
    main()