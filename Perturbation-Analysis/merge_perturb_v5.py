#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import numpy as np
import pandas as pd

MODE_ORDER = ["knockout", "mean", "znegone"]


def read_tsv_auto(fp: str) -> pd.DataFrame:
    if not os.path.exists(fp):
        raise FileNotFoundError(fp)
    return pd.read_csv(fp, sep="\t", compression="infer")


def find_mode_file(level_dir: str, metric: str, mode: str, kind: str) -> str:
    """
    kind:
      - full
      - top
      - gene_summary
    """
    candidates = [
        os.path.join(level_dir, mode, f"perturb_{metric}_{mode}.{kind}.tsv.gz"),
        os.path.join(level_dir, mode, f"perturb_{metric}_{mode}.{kind}.tsv"),
    ]
    for fp in candidates:
        if os.path.exists(fp):
            return fp
    raise FileNotFoundError(f"Missing file for level={level_dir}, mode={mode}, kind={kind}")


def sign_consistency(vals):
    x = pd.to_numeric(pd.Series(vals), errors="coerce").dropna().values
    x = x[np.abs(x) > 0]
    if len(x) == 0:
        return 0
    s = np.sign(x)
    return int(np.all(s == s[0]))


def priority_score_v2(n_supported, sign_ok, mean_abs_beta, max_abs_beta, mean_rank, mean_mean_abs_delta):
    beta_term = np.log10(float(mean_abs_beta) + 1e-12) + 12.0 if np.isfinite(mean_abs_beta) else 0.0
    max_beta_term = np.log10(float(max_abs_beta) + 1e-12) + 12.0 if np.isfinite(max_abs_beta) else 0.0
    delta_term = np.log10(float(mean_mean_abs_delta) + 1e-12) + 12.0 if np.isfinite(mean_mean_abs_delta) else 0.0
    rank_penalty = float(mean_rank) if np.isfinite(mean_rank) else 9999.0
    score = (
        100.0 * float(n_supported)
        + 20.0 * float(sign_ok)
        + 5.0 * beta_term
        + 2.0 * max_beta_term
        + 2.0 * delta_term
        - 0.05 * rank_penalty
    )
    return float(score)


def effect_score_v2(mean_abs_delta_global_mean, frac_changed_global_mean, mean_abs_beta_allmodes):
    a = np.log10(float(mean_abs_delta_global_mean) + 1e-12) + 12.0 if np.isfinite(mean_abs_delta_global_mean) else 0.0
    b = float(frac_changed_global_mean) if np.isfinite(frac_changed_global_mean) else 0.0
    c = np.log10(float(mean_abs_beta_allmodes) + 1e-12) + 12.0 if np.isfinite(mean_abs_beta_allmodes) else 0.0
    return float(10.0 * a + 50.0 * b + 2.0 * c)


def summarize_site_group(sub: pd.DataFrame) -> pd.Series:
    sub = sub.copy()
    sub["beta"] = pd.to_numeric(sub["beta"], errors="coerce")
    sub["abs_beta"] = pd.to_numeric(sub["abs_beta"], errors="coerce")
    sub["rank"] = pd.to_numeric(sub["rank"], errors="coerce")
    sub["mean_abs_delta"] = pd.to_numeric(sub["mean_abs_delta"], errors="coerce")
    sub["mean_delta"] = pd.to_numeric(sub["mean_delta"], errors="coerce")
    sub["frac_changed"] = pd.to_numeric(sub["frac_changed"], errors="coerce")

    mode_to_row = {}
    for m in MODE_ORDER:
        ss = sub.loc[sub["perturb_mode"].astype(str) == m].copy()
        if len(ss) > 0:
            if "rank" in ss.columns and ss["rank"].notna().any():
                ss = ss.sort_values("rank", ascending=True)
            mode_to_row[m] = ss.iloc[0]
        else:
            mode_to_row[m] = None

    betas = [mode_to_row[m]["beta"] if mode_to_row[m] is not None else np.nan for m in MODE_ORDER]
    ranks = [mode_to_row[m]["rank"] if mode_to_row[m] is not None else np.nan for m in MODE_ORDER]
    mads = [mode_to_row[m]["mean_abs_delta"] if mode_to_row[m] is not None else np.nan for m in MODE_ORDER]
    mds = [mode_to_row[m]["mean_delta"] if mode_to_row[m] is not None else np.nan for m in MODE_ORDER]
    fcs = [mode_to_row[m]["frac_changed"] if mode_to_row[m] is not None else np.nan for m in MODE_ORDER]

    betas_arr = pd.to_numeric(pd.Series(betas), errors="coerce").dropna()
    abs_betas_arr = betas_arr.abs()
    ranks_arr = pd.to_numeric(pd.Series(ranks), errors="coerce").dropna()
    mads_arr = pd.to_numeric(pd.Series(mads), errors="coerce").dropna()
    fcs_arr = pd.to_numeric(pd.Series(fcs), errors="coerce").dropna()

    n_supported = int(len(betas_arr))
    sign_ok = sign_consistency(betas_arr)

    mean_beta = float(betas_arr.mean()) if len(betas_arr) else np.nan
    median_beta = float(betas_arr.median()) if len(betas_arr) else np.nan
    mean_abs_beta = float(abs_betas_arr.mean()) if len(abs_betas_arr) else np.nan
    median_abs_beta = float(abs_betas_arr.median()) if len(abs_betas_arr) else np.nan
    max_abs_beta = float(abs_betas_arr.max()) if len(abs_betas_arr) else np.nan
    min_abs_beta = float(abs_betas_arr.min()) if len(abs_betas_arr) else np.nan

    mode_beta_sd = float(betas_arr.std(ddof=0)) if len(betas_arr) else np.nan
    mode_beta_range = float(betas_arr.max() - betas_arr.min()) if len(betas_arr) else np.nan

    best_rank = int(ranks_arr.min()) if len(ranks_arr) else np.nan
    mean_rank = float(ranks_arr.mean()) if len(ranks_arr) else np.nan

    mean_mean_abs_delta = float(mads_arr.mean()) if len(mads_arr) else np.nan
    max_mean_abs_delta = float(mads_arr.max()) if len(mads_arr) else np.nan

    mean_frac_changed = float(fcs_arr.mean()) if len(fcs_arr) else np.nan
    max_frac_changed = float(fcs_arr.max()) if len(fcs_arr) else np.nan

    pscore = priority_score_v2(
        n_supported=n_supported,
        sign_ok=sign_ok,
        mean_abs_beta=mean_abs_beta,
        max_abs_beta=max_abs_beta,
        mean_rank=mean_rank,
        mean_mean_abs_delta=mean_mean_abs_delta,
    )

    row0 = sub.iloc[0]
    out = {
        "source": row0["source"],
        "dataset": row0["dataset"],
        "project": row0["project"],
        "tissue": row0["tissue"],
        "group_name": row0["group_name"],
        "group_n": int(row0["group_n"]),
        "gene_name": row0["gene_name"],
        "expr_fid": row0["expr_fid"],
        "target_site": row0["target_site"],
        "target_gene": row0["target_gene"],

        "n_supported": n_supported,
        "supported_modes": ";".join([m for m in MODE_ORDER if mode_to_row[m] is not None]),
        "sign_consistent": sign_ok,

        "beta_knockout": betas[0],
        "beta_mean": betas[1],
        "beta_znegone": betas[2],

        "rank_knockout": ranks[0],
        "rank_mean": ranks[1],
        "rank_znegone": ranks[2],

        "mean_abs_delta_knockout": mads[0],
        "mean_abs_delta_mean": mads[1],
        "mean_abs_delta_znegone": mads[2],

        "mean_delta_knockout": mds[0],
        "mean_delta_mean": mds[1],
        "mean_delta_znegone": mds[2],

        "frac_changed_knockout": fcs[0],
        "frac_changed_mean": fcs[1],
        "frac_changed_znegone": fcs[2],

        "mean_beta": mean_beta,
        "median_beta": median_beta,
        "mean_abs_beta": mean_abs_beta,
        "median_abs_beta": median_abs_beta,
        "max_abs_beta": max_abs_beta,
        "min_abs_beta": min_abs_beta,
        "mode_beta_sd": mode_beta_sd,
        "mode_beta_range": mode_beta_range,

        "best_rank": best_rank,
        "mean_rank": mean_rank,

        "mean_mean_abs_delta": mean_mean_abs_delta,
        "max_mean_abs_delta": max_mean_abs_delta,
        "mean_frac_changed": mean_frac_changed,
        "max_frac_changed": max_frac_changed,

        "stable_3modes_sign": int(n_supported == 3 and sign_ok == 1),
        "priority_score_v2": pscore,
    }
    return pd.Series(out)


def summarize_gene_group(sub: pd.DataFrame) -> pd.Series:
    sub = sub.copy()
    row0 = sub.iloc[0]

    mode_to_row = {}
    for m in MODE_ORDER:
        ss = sub.loc[sub["perturb_mode"].astype(str) == m].copy()
        mode_to_row[m] = ss.iloc[0] if len(ss) > 0 else None

    def _get(m, col):
        if mode_to_row[m] is None:
            return np.nan
        return mode_to_row[m][col]

    madg = [_get(m, "mean_abs_delta_global") for m in MODE_ORDER]
    mdg = [_get(m, "mean_delta_global") for m in MODE_ORDER]
    rmsg = [_get(m, "rms_delta_global") for m in MODE_ORDER]
    fcg = [_get(m, "frac_changed_global") for m in MODE_ORDER]
    mab = [_get(m, "mean_abs_beta_allsites") for m in MODE_ORDER]

    madg_arr = pd.to_numeric(pd.Series(madg), errors="coerce").dropna()
    mdg_arr = pd.to_numeric(pd.Series(mdg), errors="coerce").dropna()
    rmsg_arr = pd.to_numeric(pd.Series(rmsg), errors="coerce").dropna()
    fcg_arr = pd.to_numeric(pd.Series(fcg), errors="coerce").dropna()
    mab_arr = pd.to_numeric(pd.Series(mab), errors="coerce").dropna()

    mean_abs_delta_global_mean = float(madg_arr.mean()) if len(madg_arr) else np.nan
    mean_delta_global_mean = float(mdg_arr.mean()) if len(mdg_arr) else np.nan
    rms_delta_global_mean = float(rmsg_arr.mean()) if len(rmsg_arr) else np.nan
    frac_changed_global_mean = float(fcg_arr.mean()) if len(fcg_arr) else np.nan
    mean_abs_beta_allmodes = float(mab_arr.mean()) if len(mab_arr) else np.nan

    escore = effect_score_v2(
        mean_abs_delta_global_mean=mean_abs_delta_global_mean,
        frac_changed_global_mean=frac_changed_global_mean,
        mean_abs_beta_allmodes=mean_abs_beta_allmodes,
    )

    out = {
        "source": row0["source"],
        "dataset": row0["dataset"],
        "project": row0["project"],
        "tissue": row0["tissue"],
        "group_name": row0["group_name"],
        "group_n": int(row0["group_n"]),
        "gene_name": row0["gene_name"],
        "expr_fid": row0["expr_fid"],

        "mean_delta_global_knockout": mdg[0],
        "mean_delta_global_mean": mdg[1],
        "mean_delta_global_znegone": mdg[2],

        "mean_abs_delta_global_knockout": madg[0],
        "mean_abs_delta_global_meanmode": madg[1],
        "mean_abs_delta_global_znegone": madg[2],

        "rms_delta_global_knockout": rmsg[0],
        "rms_delta_global_meanmode": rmsg[1],
        "rms_delta_global_znegone": rmsg[2],

        "frac_changed_global_knockout": fcg[0],
        "frac_changed_global_meanmode": fcg[1],
        "frac_changed_global_znegone": fcg[2],

        "mean_abs_beta_allsites_knockout": mab[0],
        "mean_abs_beta_allsites_meanmode": mab[1],
        "mean_abs_beta_allsites_znegone": mab[2],

        "mean_delta_global_mean_over_modes": mean_delta_global_mean,
        "mean_abs_delta_global_mean_over_modes": mean_abs_delta_global_mean,
        "rms_delta_global_mean_over_modes": rms_delta_global_mean,
        "frac_changed_global_mean_over_modes": frac_changed_global_mean,
        "mean_abs_beta_allsites_mean_over_modes": mean_abs_beta_allmodes,

        "effect_score_v2": escore,
    }
    return pd.Series(out)


def merge_one_level(root: str, level: str, metric: str):
    level_dir = os.path.join(root, level)
    if not os.path.isdir(level_dir):
        raise FileNotFoundError(f"Missing directory: {level_dir}")

    # ---------------- site long ----------------
    site_dfs = []
    for mode in MODE_ORDER:
        fp = find_mode_file(level_dir, metric, mode, "full")
        df = read_tsv_auto(fp)
        if len(df) > 0:
            site_dfs.append(df)

    if not site_dfs:
        raise RuntimeError(f"No site files found under {level_dir}")

    site_long = pd.concat(site_dfs, axis=0, ignore_index=True)
    site_long["perturb_mode"] = pd.Categorical(site_long["perturb_mode"], categories=MODE_ORDER, ordered=True)

    site_long = site_long.sort_values(
        ["group_name", "gene_name", "target_site", "perturb_mode", "rank"],
        ascending=[True, True, True, True, True]
    ).reset_index(drop=True)

    site_key = ["group_name", "gene_name", "target_site"]
    site_summary = (
        site_long.groupby(site_key, as_index=False, sort=False)
        .apply(summarize_site_group)
        .reset_index(drop=True)
    )

    site_summary = site_summary.sort_values(
        ["n_supported", "sign_consistent", "priority_score_v2", "mean_abs_beta", "best_rank"],
        ascending=[False, False, False, False, True]
    ).reset_index(drop=True)

    # ---------------- gene long ----------------
    gene_dfs = []
    for mode in MODE_ORDER:
        fp = find_mode_file(level_dir, metric, mode, "gene_summary")
        df = read_tsv_auto(fp)
        if len(df) > 0:
            gene_dfs.append(df)

    if not gene_dfs:
        raise RuntimeError(f"No gene summary files found under {level_dir}")

    gene_long = pd.concat(gene_dfs, axis=0, ignore_index=True)
    gene_long["perturb_mode"] = pd.Categorical(gene_long["perturb_mode"], categories=MODE_ORDER, ordered=True)

    gene_long = gene_long.sort_values(
        ["group_name", "gene_name", "perturb_mode"],
        ascending=[True, True, True]
    ).reset_index(drop=True)

    gene_key = ["group_name", "gene_name"]
    gene_summary = (
        gene_long.groupby(gene_key, as_index=False, sort=False)
        .apply(summarize_gene_group)
        .reset_index(drop=True)
    )

    gene_summary = gene_summary.sort_values(
        ["effect_score_v2", "mean_abs_delta_global_mean_over_modes", "frac_changed_global_mean_over_modes"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    return site_long, site_summary, gene_long, gene_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Perturbation output root directory.")
    ap.add_argument("--level", required=True,
                    choices=["all", "source", "dataset", "project", "source_project", "tissue"])
    ap.add_argument("--metric", default="ratio", choices=["ratio", "logit"])
    args = ap.parse_args()

    site_long, site_summary, gene_long, gene_summary = merge_one_level(
        root=args.root,
        level=args.level,
        metric=args.metric,
    )

    out_dir = os.path.join(args.root, "merged", args.level)
    os.makedirs(out_dir, exist_ok=True)

    site_long_fp = os.path.join(out_dir, f"{args.metric}.{args.level}.site.long.tsv.gz")
    site_summary_fp = os.path.join(out_dir, f"{args.metric}.{args.level}.site.summary.tsv.gz")
    gene_long_fp = os.path.join(out_dir, f"{args.metric}.{args.level}.gene.long.tsv.gz")
    gene_summary_fp = os.path.join(out_dir, f"{args.metric}.{args.level}.gene.summary.tsv.gz")

    site_long.to_csv(site_long_fp, sep="\t", index=False, compression="gzip")
    site_summary.to_csv(site_summary_fp, sep="\t", index=False, compression="gzip")
    gene_long.to_csv(gene_long_fp, sep="\t", index=False, compression="gzip")
    gene_summary.to_csv(gene_summary_fp, sep="\t", index=False, compression="gzip")

    print("[DONE]")
    print("site long    :", site_long_fp, "rows =", len(site_long))
    print("site summary :", site_summary_fp, "rows =", len(site_summary))
    print("gene long    :", gene_long_fp, "rows =", len(gene_long))
    print("gene summary :", gene_summary_fp, "rows =", len(gene_summary))

    if len(site_summary) > 0:
        print("\n[TOP 10 site summary]")
        show_cols = [
            "group_name", "gene_name", "target_site", "target_gene",
            "n_supported", "sign_consistent",
            "beta_knockout", "beta_mean", "beta_znegone",
            "mean_abs_beta", "mean_mean_abs_delta", "priority_score_v2"
        ]
        print(site_summary[show_cols].head(10).to_string(index=False))

    if len(gene_summary) > 0:
        print("\n[TOP 10 gene summary]")
        show_cols = [
            "group_name", "gene_name",
            "mean_abs_delta_global_mean_over_modes",
            "frac_changed_global_mean_over_modes",
            "mean_abs_beta_allsites_mean_over_modes",
            "effect_score_v2"
        ]
        print(gene_summary[show_cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
