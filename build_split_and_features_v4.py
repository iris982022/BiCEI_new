import os
import re
import json
import numpy as np
import pandas as pd
from config_bi_xattn_v4 import *
from context_bi_v4 import (
    context_counts,
    prepare_condition_metadata,
    split_context_support,
)

patE = re.compile(r"^expr(\d+)$", re.I)
patA = re.compile(r"^edi(\d+)_A$", re.I)
patB = re.compile(r"^edi(\d+)_B$", re.I)


def detect_columns(data_tsv):
    cols = pd.read_csv(data_tsv, sep="\t", nrows=0).columns.tolist()
    expr_cols = sorted([c for c in cols if patE.match(str(c))], key=lambda x: int(patE.match(str(x)).group(1)))
    ediA, ediB = {}, {}
    for c in cols:
        c = str(c)
        ma = patA.match(c)
        if ma:
            ediA[int(ma.group(1))] = c
        mb = patB.match(c)
        if mb:
            ediB[int(mb.group(1))] = c
    site_ids = sorted(set(ediA) & set(ediB))
    return expr_cols, site_ids, ediA, ediB


def build_condition_df():
    cond = pd.read_csv(CONDITIONS_TSV, sep="\t")
    return prepare_condition_metadata(cond, missing_token=CONDITION_MISSING_TOKEN)


def load_sample_ids(data_tsv):
    x = pd.read_csv(data_tsv, sep="\t", usecols=["sample_id", "sample_name"])
    x["sample_id"] = x["sample_id"].astype(str)
    x["sample_name"] = x["sample_name"].astype(str)
    return x


def random_split(n, seed, train_frac, val_frac):
    if n < 3:
        raise ValueError("At least three samples are required for train/validation/test splitting.")
    if not (0 < train_frac < 1 and 0 < val_frac < 1 and train_frac + val_frac < 1):
        raise ValueError("Split fractions must be positive and leave a non-empty target test fraction.")
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    ntr = int(n * train_frac)
    nva = int(n * val_frac)
    return idx[:ntr], idx[ntr:ntr + nva], idx[ntr + nva:]


def grouped_split(groups, seed, train_frac, val_frac):
    gs = pd.Series(groups).astype(str)
    uniq = np.array(sorted(gs.unique().tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    ng = len(uniq)
    if ng < 3:
        raise ValueError("Grouped splitting requires at least three distinct groups.")
    if not (0 < train_frac < 1 and 0 < val_frac < 1 and train_frac + val_frac < 1):
        raise ValueError("Split fractions must be positive and leave a non-empty target test fraction.")
    ng_tr = min(max(1, int(ng * train_frac)), ng - 2)
    ng_va = min(max(1, int(ng * val_frac)), ng - ng_tr - 1)
    g_tr = set(uniq[:ng_tr])
    g_va = set(uniq[ng_tr:ng_tr + ng_va])
    idx = np.arange(len(gs))
    tr = idx[gs.isin(g_tr).values]
    va = idx[gs.isin(g_va).values]
    te = idx[~(gs.isin(g_tr | g_va)).values]
    return tr, va, te


def audit_split(meta, tr, va, te, group_col=None):
    split_sets = [set(map(int, x)) for x in (tr, va, te)]
    if split_sets[0] & split_sets[1] or split_sets[0] & split_sets[2] or split_sets[1] & split_sets[2]:
        raise RuntimeError("Train, validation, and test sample indices overlap.")
    if set.union(*split_sets) != set(range(len(meta))):
        raise RuntimeError("Train, validation, and test indices do not cover every sample exactly once.")

    group_lists = None
    if group_col is not None:
        group_lists = {
            "train": sorted(meta.iloc[tr][group_col].astype(str).unique().tolist()),
            "val": sorted(meta.iloc[va][group_col].astype(str).unique().tolist()),
            "test": sorted(meta.iloc[te][group_col].astype(str).unique().tolist()),
        }
        group_sets = {k: set(v) for k, v in group_lists.items()}
        if (
            group_sets["train"] & group_sets["val"]
            or group_sets["train"] & group_sets["test"]
            or group_sets["val"] & group_sets["test"]
        ):
            raise RuntimeError(f"{group_col} groups overlap across data splits.")
    return group_lists


def acc_stats_expr_train(data_tsv, cols, train_rows_mask):
    p = len(cols)
    s1 = np.zeros(p, np.float64)
    s2 = np.zeros(p, np.float64)
    cnt = np.zeros(p, np.int64)
    start = 0
    for chunk in pd.read_csv(data_tsv, sep="\t", usecols=cols, chunksize=CHUNK_ROWS):
        end = start + len(chunk)
        mask = train_rows_mask[start:end]
        if mask.any():
            X = chunk.loc[mask, cols].to_numpy(np.float64, copy=False)
            fin = np.isfinite(X)
            cnt += fin.sum(axis=0)
            X0 = np.where(fin, X, 0.0)
            s1 += X0.sum(axis=0)
            s2 += (X0 * X0).sum(axis=0)
        start = end
    mean = s1 / np.maximum(cnt, 1)
    var = np.maximum(s2 / np.maximum(cnt, 1) - mean * mean, 0.0)
    return mean, var, cnt


def acc_stats_site_train(data_tsv, A_cols, B_cols, train_rows_mask):
    p = len(A_cols)
    n_nonzero = np.zeros(p, np.int64)
    s1 = np.zeros(p, np.float64)
    s2 = np.zeros(p, np.float64)
    cnt = np.zeros(p, np.int64)
    start = 0
    usecols = A_cols + B_cols
    for chunk in pd.read_csv(data_tsv, sep="\t", usecols=usecols, chunksize=CHUNK_ROWS):
        end = start + len(chunk)
        mask = train_rows_mask[start:end]
        if mask.any():
            A = chunk.loc[mask, A_cols].to_numpy(np.float64, copy=False)
            B = chunk.loc[mask, B_cols].to_numpy(np.float64, copy=False)
            cov = A + B
            n_nonzero += (cov > 0).sum(axis=0)
            valid = cov >= MIN_COV_TRAIN
            y = np.full_like(A, np.nan, dtype=np.float64)
            y[valid] = np.log((B[valid] + EPS) / (A[valid] + EPS))
            y = np.clip(y, -LOGIT_CLIP, LOGIT_CLIP)
            fin = np.isfinite(y)
            cnt += fin.sum(axis=0)
            y0 = np.where(fin, y, 0.0)
            s1 += y0.sum(axis=0)
            s2 += (y0 * y0).sum(axis=0)
        start = end
    mean = s1 / np.maximum(cnt, 1)
    var = np.maximum(s2 / np.maximum(cnt, 1) - mean * mean, 0.0)
    return n_nonzero, mean, var, cnt


def main():
    expr_cols, site_ids, ediA, ediB = detect_columns(DATA_TSV)
    samp = load_sample_ids(DATA_TSV)
    if REQUIRE_MANUSCRIPT_INPUT_PROFILE:
        if len(samp) != MANUSCRIPT_N_SAMPLES:
            raise ValueError(
                f"Expected the manuscript cohort of {MANUSCRIPT_N_SAMPLES} samples, "
                f"but found {len(samp)}. Set BICEI_REQUIRE_MANUSCRIPT_INPUT_PROFILE=0 "
                "only for an explicitly non-manuscript run."
            )
        if len(expr_cols) != MANUSCRIPT_N_EXPR_CANDIDATES:
            raise ValueError(
                f"Expected {MANUSCRIPT_N_EXPR_CANDIDATES} expression candidates after the "
                f"upstream {EXPR_UPSTREAM_MIN_PREVALENCE:.0%} prevalence screen, but found "
                f"{len(expr_cols)}. Run data/validate_preprocessed_input.py first."
            )
    cond = build_condition_df()
    meta = samp.merge(
        cond,
        how="left",
        left_on="sample_name",
        right_on="input_id",
        validate="many_to_one",
        indicator=True,
        sort=False,
    )
    if len(meta) != len(samp):
        raise RuntimeError("Metadata join changed the number of samples.")
    if (meta["_merge"] != "both").any():
        examples = meta.loc[meta["_merge"] != "both", "sample_name"].head(5).tolist()
        raise ValueError(f"Sample metadata are missing for sample_name values such as: {examples}")
    meta = meta.drop(columns=["_merge"])

    # keep explicit columns for downstream reports
    for c in ["source", "project", "sample_type", "tissue", "tumor_or_disease", "cond_key"]:
        if c not in meta.columns:
            meta[c] = "NA"
        meta[c] = meta[c].fillna("NA").astype(str)

    n = len(meta)
    if SPLIT_MODE == "random":
        tr, va, te = random_split(n, SPLIT_SEED, TRAIN_FRAC, VAL_FRAC)
    elif SPLIT_MODE == "group_project":
        tr, va, te = grouped_split(meta["project"].values, SPLIT_SEED, TRAIN_FRAC, VAL_FRAC)
    elif SPLIT_MODE == "group_tissue":
        tr, va, te = grouped_split(meta["tissue"].values, SPLIT_SEED, TRAIN_FRAC, VAL_FRAC)
    else:
        raise ValueError(f"Unknown SPLIT_MODE: {SPLIT_MODE}")

    split_group_col = {"group_project": "project", "group_tissue": "tissue"}.get(SPLIT_MODE)
    split_groups = audit_split(meta, tr, va, te, group_col=split_group_col)

    train_mask = np.zeros(n, dtype=bool)
    train_mask[tr] = True

    me = pd.read_csv(MAP_EXPR, sep="\t")
    me["feature_id"] = me["feature_id"].astype(str).str.strip()
    me["gene_name"] = me["gene_name"].astype(str).str.strip().str.upper()
    expr2gene = dict(zip(me["feature_id"], me["gene_name"]))

    wl = set([g.strip().upper() for g in WHITELIST_GENES])
    expr_wl = [c for c in expr_cols if expr2gene.get(c, "") in wl]

    print(
        "[STEP] Train-only expression feature selection from the upstream "
        f"{len(expr_cols):,}-gene prevalence-filtered matrix"
    )
    _, E_var, E_cnt = acc_stats_expr_train(DATA_TSV, expr_cols, train_mask)
    wl_set = set(expr_wl)
    need = max(KEEP_EXPR, len(expr_wl)) - len(expr_wl)
    cand_idx = [i for i, c in enumerate(expr_cols) if (c not in wl_set) and (E_cnt[i] > 0) and (E_var[i] >= VAR_MIN_E)]
    if len(cand_idx) < need:
        cand_idx = [i for i, c in enumerate(expr_cols) if (c not in wl_set) and (E_cnt[i] > 0)]
    pick = [expr_cols[cand_idx[i]] for i in np.argsort(-E_var[cand_idx])[:need]]
    expr_keep = sorted(expr_wl + pick, key=lambda x: int(patE.match(x).group(1)))

    print("[STEP] Train-only editing-site filtering")
    A_cols_all = [ediA[s] for s in site_ids]
    B_cols_all = [ediB[s] for s in site_ids]
    nz, _, site_var, site_cnt = acc_stats_site_train(DATA_TSV, A_cols_all, B_cols_all, train_mask)

    nz_frac = nz / max(len(tr), 1)
    keep_site_mask = (nz_frac >= MIN_SITE_NONZERO_FRAC) & (site_cnt > 0) & (site_var >= MIN_SITE_VAR_LOGIT)
    site_keep = [site_ids[i] for i in range(len(site_ids)) if keep_site_mask[i]]
    if KEEP_SITE < len(site_keep):
        sub_idx = np.where(keep_site_mask)[0]
        order = sub_idx[np.argsort(-site_var[sub_idx])[:KEEP_SITE]]
        site_keep = [site_ids[i] for i in order]
    site_keep = sorted(site_keep)

    support = split_context_support(meta, tr, va, te)
    unseen_contexts = support["unseen_in_validation"] + support["unseen_in_test"]
    if unseen_contexts:
        raise ValueError(
            "Evaluation contains neural condition ids not represented in training: "
            f"{sorted(set(unseen_contexts))}. The manuscript model requires both released "
            "source/status condition ids to be represented in training."
        )

    all_cond_vocab = sorted(meta["cond_key"].astype(str).unique().tolist())
    if all_cond_vocab != MANUSCRIPT_CONDITION_VOCAB:
        raise ValueError(
            "The manuscript checkpoints require the two observed condition keys "
            f"{MANUSCRIPT_CONDITION_VOCAB}, but the supplied metadata produced "
            f"{all_cond_vocab}. Check the source/status metadata."
        )
    cond_vocab = sorted(meta.iloc[tr]["cond_key"].astype(str).unique().tolist())
    cond2id = {k: i for i, k in enumerate(cond_vocab)}
    meta["cond_id"] = meta["cond_key"].map(cond2id).astype(int)

    meta.to_csv(os.path.join(SPLIT_DIR, "sample_meta.tsv"), sep="\t", index=False)
    np.save(os.path.join(SPLIT_DIR, "idx_train.npy"), tr)
    np.save(os.path.join(SPLIT_DIR, "idx_val.npy"), va)
    np.save(os.path.join(SPLIT_DIR, "idx_test.npy"), te)
    pd.Series(expr_keep).to_csv(os.path.join(SPLIT_DIR, "expr_keep.txt"), index=False, header=False)
    pd.Series(site_keep).to_csv(os.path.join(SPLIT_DIR, "site_keep.txt"), index=False, header=False)
    with open(os.path.join(SPLIT_DIR, "cond_vocab.json"), "w") as f:
        json.dump(cond_vocab, f, indent=2)

    info = {
        "n_samples": int(n),
        "n_expr_candidates_input": int(len(expr_cols)),
        "expression_prevalence_filter_applied_upstream": True,
        "expression_upstream_minimum_prevalence": float(EXPR_UPSTREAM_MIN_PREVALENCE),
        "manuscript_input_profile_required": bool(REQUIRE_MANUSCRIPT_INPUT_PROFILE),
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test": int(len(te)),
        "n_expr_keep": int(len(expr_keep)),
        "n_site_keep": int(len(site_keep)),
        "split_mode": SPLIT_MODE,
        "split_seed": int(SPLIT_SEED),
        "target_train_fraction": float(TRAIN_FRAC),
        "target_validation_fraction": float(VAL_FRAC),
        "target_test_fraction": float(1.0 - TRAIN_FRAC - VAL_FRAC),
        "observed_train_fraction": float(len(tr) / max(n, 1)),
        "observed_validation_fraction": float(len(va) / max(n, 1)),
        "observed_test_fraction": float(len(te) / max(n, 1)),
        "split_group_column": split_group_col,
        "split_groups": split_groups,
        "neural_context_mode": CONTEXT_MODE,
        "neural_condition_fields": COND_FIELDS,
        "neural_condition_serialization_fields": COND_SERIALIZATION_FIELDS,
        "neural_condition_vocab": cond_vocab,
        "neural_condition_counts": context_counts(meta),
        "neural_condition_support_by_split": support,
        "downstream_grouping_field": "project",
    }
    with open(os.path.join(SPLIT_DIR, "split_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
