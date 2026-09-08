
from __future__ import annotations

import argparse
import json
import math
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MAP_EXPR = os.environ.get("BICEI_MAP_EXPR", os.path.join(REPO_DIR, "data", "mapping_features_expr.tsv"))
DEFAULT_MAP_EDIT = os.environ.get("BICEI_MAP_EDIT", os.path.join(REPO_DIR, "data", "mapping_features_edit.tsv"))
DEFAULT_RUN_DIR = os.environ.get("BICEI_RUN_DIR", os.path.join(REPO_DIR, "runs", "bicei_v4"))
DEFAULT_SPLIT_DIR = os.path.join(DEFAULT_RUN_DIR, "split")
DEFAULT_CACHE_DIR = os.path.join(DEFAULT_RUN_DIR, "cache")
DEFAULT_MODEL_DIR = os.path.join(DEFAULT_RUN_DIR, "model")
DEFAULT_DEVICE = "cuda"
DEFAULT_DTYPE = "float32"
DEFAULT_FINAL_CKPT_PHASE = "phase4_joint_Alight"
DEFAULT_DOWNSTREAM_GROUPING_FIELD = "project"


EXPR_ID_CANDIDATES = [
    "feature_id",
    "expr_feature_id",
    "expr_id",
    "expression_feature_id",
    "id",
]
SITE_ID_CANDIDATES = [
    "site_id",
    "editing_site_id",
    "edit_site_id",
    "feature_id",
    "id",
]
GENE_ID_CANDIDATES = [
    "gene_id",
    "ensembl_gene_id",
    "geneid",
]
GENE_NAME_CANDIDATES = [
    "gene_name",
    "gene_symbol",
    "symbol",
]
CHROM_CANDIDATES = ["chr", "chrom", "chromosome", "seqname"]
POS_CANDIDATES = ["position", "pos", "genomic_pos", "site_pos", "start"]
END_CANDIDATES = ["end", "stop"]
STRAND_CANDIDATES = ["strand"]
REGION_CANDIDATES = ["region", "region_type", "feature_type", "annotation"]
TRANSCRIPT_ID_CANDIDATES = ["transcript_id", "tx_id", "ensembl_transcript_id"]

PAT_EXPR_NUM = re.compile(r"(\d+)")
PAT_INT = re.compile(r"(-?\d+)")
PAT_FILTER_SEP = re.compile(r"[\s\-/]+")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="E->I perturbation beta analysis for BiCEI-FM")
    ap.add_argument("--cache_dir", default=DEFAULT_CACHE_DIR)
    ap.add_argument("--split_dir", default=DEFAULT_SPLIT_DIR)
    ap.add_argument("--model_dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--map_expr", default=DEFAULT_MAP_EXPR)
    ap.add_argument("--map_edit", default=DEFAULT_MAP_EDIT)
    ap.add_argument("--checkpoint", default=None,
                    help="Optional full checkpoint path. Default: MODEL_DIR/FINAL_CKPT_PHASE_best.pt")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--source", nargs="*", default=None,
                    help="Optional source filter(s), e.g. TCGA GTEx or TCGA,GTEx")
    ap.add_argument("--tissue", nargs="*", default=None,
                    help="Optional tissue filter(s), e.g. BRAIN NERVE")
    ap.add_argument("--project", nargs="*", default=None,
                    help="Optional project filter(s), e.g. BRCA CHOL")
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--mode", default="minus_sd", choices=["ko_like", "set_to_mean", "minus_sd"])
    ap.add_argument("--ko_value", type=float, default=-10.0,
                    help="Standardized expression clamp used by ko_like mode.")
    ap.add_argument("--sample_batch_size", type=int, default=24)
    ap.add_argument("--gene_chunk_size", type=int, default=16)
    ap.add_argument("--candidate_expr_file", default=None,
                    help="Optional text file listing expr feature IDs to analyze (one per line).")
    ap.add_argument("--max_expr", type=int, default=None,
                    help="Optional cap after candidate filtering, useful for smoke tests.")
    ap.add_argument("--top_e", type=int, default=10,
                    help="Top E features to export for enrichment.")
    ap.add_argument("--top_e_for_sites", type=int, default=5,
                    help="Top E features for Step 2 site-level export.")
    ap.add_argument("--top_i_per_e", type=int, default=30,
                    help="Top I sites to export for each selected E.")
    ap.add_argument("--min_site_valid_count", type=int, default=0,
                    help="Optional valid-sample threshold used only in ranking / export summaries.")
    ap.add_argument("--min_valid_fraction", type=float, default=0.0,
                    help="Optional valid-sample fraction threshold in [0,1], applied on the filtered sample subset.")
    ap.add_argument("--out_dir", required=True)
    return ap.parse_args()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def save_xlsx(df: pd.DataFrame, path: str) -> None:
    try:
        df.to_excel(path, index=False, engine="openpyxl")
    except ModuleNotFoundError:
        csv_path = os.path.splitext(path)[0] + ".csv"
        print(f"[WARN] openpyxl is not installed; saving CSV instead: {csv_path}")
        df.to_csv(csv_path, index=False)


def load_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def parse_filter_values(values: Optional[Sequence[str]]) -> Optional[List[str]]:
    if values is None:
        return None
    out: List[str] = []
    for raw in values:
        if raw is None:
            continue
        for part in str(raw).split(","):
            part = part.strip()
            if part:
                out.append(part)
    if not out:
        return None
    # Preserve user order while de-duplicating.
    seen = set()
    uniq = []
    for x in out:
        xu = x.upper()
        if xu not in seen:
            seen.add(xu)
            uniq.append(x)
    return uniq


def normalize_filter_token(x: object) -> str:
    s = str(x).strip().upper()
    s = PAT_FILTER_SEP.sub("_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def torch_load_state(path: str, device: torch.device) -> dict:
    import torch

    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def load_memmap_2d(path: str, shape: Tuple[int, int], dtype: str) -> np.memmap:
    return np.memmap(path, dtype=np.dtype(dtype), mode="r", shape=shape)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def first_matching_column(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        hit = lower_map.get(cand.lower())
        if hit is not None:
            return hit
    return None


def clean_text_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip()


def extract_first_int(s: pd.Series) -> pd.Series:
    return pd.to_numeric(clean_text_series(s).str.extract(PAT_INT, expand=False), errors="coerce")


def find_expr_key_column(df: pd.DataFrame, expr_keep: Sequence[str]) -> Optional[str]:
    expr_set = set(map(str, expr_keep))
    hit = first_matching_column(df, EXPR_ID_CANDIDATES)
    if hit is not None:
        score = clean_text_series(df[hit]).isin(expr_set).sum()
        if score > 0:
            return hit

    best_col = None
    best_score = -1
    for col in df.columns:
        score = clean_text_series(df[col]).isin(expr_set).sum()
        if score > best_score:
            best_score = score
            best_col = col
    return best_col if best_score > 0 else None


def find_site_key_column(df: pd.DataFrame, site_keep: Sequence[int]) -> Optional[str]:
    site_set = set(int(x) for x in site_keep)
    hit = first_matching_column(df, SITE_ID_CANDIDATES)
    if hit is not None:
        score = extract_first_int(df[hit]).isin(site_set).sum()
        if score > 0:
            return hit

    best_col = None
    best_score = -1
    for col in df.columns:
        score = extract_first_int(df[col]).isin(site_set).sum()
        if score > best_score:
            best_score = score
            best_col = col
    return best_col if best_score > 0 else None


def extract_standard_value(df: pd.DataFrame, candidates: Sequence[str]) -> pd.Series:
    col = first_matching_column(df, candidates)
    if col is None:
        return pd.Series([pd.NA] * len(df), index=df.index, dtype="object")
    return clean_text_series(df[col]).replace({"nan": pd.NA, "None": pd.NA, "": pd.NA})


def extract_standard_numeric(df: pd.DataFrame, candidates: Sequence[str]) -> pd.Series:
    col = first_matching_column(df, candidates)
    if col is None:
        return pd.Series([pd.NA] * len(df), index=df.index, dtype="Int64")
    return pd.to_numeric(df[col], errors="coerce").astype("Int64")


def parse_expr_number(expr_feature_id: str) -> Optional[int]:
    m = PAT_EXPR_NUM.search(str(expr_feature_id))
    return int(m.group(1)) if m else None


def load_selected_expr(split_dir: str) -> List[str]:
    return pd.read_csv(os.path.join(split_dir, "expr_keep.txt"), header=None)[0].astype(str).tolist()


def load_selected_sites(split_dir: str) -> List[int]:
    return pd.read_csv(os.path.join(split_dir, "site_keep.txt"), header=None)[0].astype(int).tolist()


def load_full_sample_meta(split_dir: str) -> pd.DataFrame:
    meta = pd.read_csv(os.path.join(split_dir, "sample_meta.tsv"), sep="\t")
    meta = normalize_columns(meta)
    for col in ["source", "tissue", "project", "sample_type", "tumor_or_disease", "sample_id", "sample_name"]:
        if col in meta.columns:
            meta[col] = meta[col].astype(str).str.strip()
    meta["row_index"] = np.arange(len(meta), dtype=np.int64)
    return meta


def apply_sample_filters(
    meta_full: pd.DataFrame,
    split_idx: np.ndarray,
    source_filters: Optional[Sequence[str]],
    tissue_filters: Optional[Sequence[str]],
    project_filters: Optional[Sequence[str]],
) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, List[str]]]:
    sub = meta_full.iloc[split_idx].copy()
    mask = np.ones(len(sub), dtype=bool)
    used_filters: Dict[str, List[str]] = {}

    def _apply(col: str, vals: Optional[Sequence[str]]) -> None:
        nonlocal mask, used_filters
        if vals is None:
            return
        if col not in sub.columns:
            raise KeyError(f"sample_meta.tsv does not contain required column: {col}")
        vals_up = [normalize_filter_token(v) for v in vals if str(v).strip()]
        if not vals_up:
            return
        used_filters[col] = list(vals)
        cur = sub[col].astype(str).map(normalize_filter_token).isin(vals_up).to_numpy()
        mask &= cur

    _apply("source", source_filters)
    _apply("tissue", tissue_filters)
    _apply("project", project_filters)

    sub = sub.loc[mask].reset_index(drop=True)
    filtered_idx = sub["row_index"].to_numpy(dtype=np.int64)
    return filtered_idx, sub, used_filters


def compute_effective_min_site_valid_count(
    n_samples: int,
    min_site_valid_count: int,
    min_valid_fraction: float,
) -> int:
    if min_valid_fraction < 0.0 or min_valid_fraction > 1.0:
        raise ValueError("--min_valid_fraction must be between 0 and 1.")
    frac_count = int(math.ceil(float(n_samples) * float(min_valid_fraction)))
    return max(int(min_site_valid_count), frac_count)


def load_expr_annotations(map_expr_path: str, expr_keep: Sequence[str]) -> pd.DataFrame:
    base = pd.DataFrame({
        "expr_model_idx": np.arange(len(expr_keep), dtype=np.int64),
        "expr_feature_id": list(map(str, expr_keep)),
    })
    base["expr_feature_num"] = base["expr_feature_id"].map(parse_expr_number).astype("Int64")

    if not os.path.exists(map_expr_path):
        base["expr_gene_id"] = pd.NA
        base["expr_gene_name"] = pd.NA
        return base

    ann = normalize_columns(pd.read_csv(map_expr_path, sep="\t", dtype=str, low_memory=False))
    key_col = find_expr_key_column(ann, expr_keep)
    if key_col is None:
        base["expr_gene_id"] = pd.NA
        base["expr_gene_name"] = pd.NA
        return base

    ann["_expr_feature_id"] = clean_text_series(ann[key_col])
    ann = ann.drop_duplicates("_expr_feature_id", keep="first").copy()
    ann["expr_gene_id"] = extract_standard_value(ann, GENE_ID_CANDIDATES)
    ann["expr_gene_name"] = extract_standard_value(ann, GENE_NAME_CANDIDATES)

    keep_cols = ["_expr_feature_id", "expr_gene_id", "expr_gene_name"]
    raw_cols = [c for c in ann.columns if c not in keep_cols]
    ann = ann[keep_cols + raw_cols].copy()
    rename_map = {c: f"expr_ann__{c}" for c in raw_cols}
    ann = ann.rename(columns=rename_map)

    out = base.merge(ann, left_on="expr_feature_id", right_on="_expr_feature_id", how="left")
    out = out.drop(columns=["_expr_feature_id"])
    return out


def build_site_label(chrom: pd.Series, pos: pd.Series, strand: pd.Series) -> pd.Series:
    out = []
    for c, p, s in zip(chrom.tolist(), pos.tolist(), strand.tolist()):
        if pd.isna(c) or pd.isna(p):
            out.append(pd.NA)
            continue
        if pd.isna(s):
            out.append(f"{c}:{int(p)}")
        else:
            out.append(f"{c}:{int(p)}:{s}")
    return pd.Series(out, index=chrom.index, dtype="object")


def load_site_annotations(map_edit_path: str, site_keep: Sequence[int]) -> pd.DataFrame:
    base = pd.DataFrame({
        "site_model_idx": np.arange(len(site_keep), dtype=np.int64),
        "site_id": np.asarray(site_keep, dtype=np.int64),
    })
    base["site_feature_A_col"] = base["site_id"].map(lambda x: f"edi{int(x)}_A")
    base["site_feature_B_col"] = base["site_id"].map(lambda x: f"edi{int(x)}_B")

    if not os.path.exists(map_edit_path):
        for col in [
            "site_gene_id", "site_gene_name", "site_chrom", "site_position",
            "site_end", "site_strand", "site_region", "site_transcript_id",
            "site_label",
        ]:
            base[col] = pd.NA
        return base

    ann = normalize_columns(pd.read_csv(map_edit_path, sep="\t", dtype=str, low_memory=False))
    key_col = find_site_key_column(ann, site_keep)
    if key_col is None:
        for col in [
            "site_gene_id", "site_gene_name", "site_chrom", "site_position",
            "site_end", "site_strand", "site_region", "site_transcript_id",
            "site_label",
        ]:
            base[col] = pd.NA
        return base

    ann["_site_id"] = extract_first_int(ann[key_col]).astype("Int64")
    ann = ann.dropna(subset=["_site_id"]).copy()
    ann["_site_id"] = ann["_site_id"].astype(int)
    ann = ann.drop_duplicates("_site_id", keep="first").copy()

    ann["site_gene_id"] = extract_standard_value(ann, GENE_ID_CANDIDATES)
    ann["site_gene_name"] = extract_standard_value(ann, GENE_NAME_CANDIDATES)
    ann["site_chrom"] = extract_standard_value(ann, CHROM_CANDIDATES)
    ann["site_position"] = extract_standard_numeric(ann, POS_CANDIDATES)
    ann["site_end"] = extract_standard_numeric(ann, END_CANDIDATES)
    ann["site_strand"] = extract_standard_value(ann, STRAND_CANDIDATES)
    ann["site_region"] = extract_standard_value(ann, REGION_CANDIDATES)
    ann["site_transcript_id"] = extract_standard_value(ann, TRANSCRIPT_ID_CANDIDATES)
    ann["site_label"] = build_site_label(ann["site_chrom"], ann["site_position"], ann["site_strand"])

    keep_cols = [
        "_site_id", "site_gene_id", "site_gene_name", "site_chrom", "site_position",
        "site_end", "site_strand", "site_region", "site_transcript_id", "site_label",
    ]
    raw_cols = [c for c in ann.columns if c not in keep_cols]
    ann = ann[keep_cols + raw_cols].copy()
    rename_map = {c: f"site_ann__{c}" for c in raw_cols}
    ann = ann.rename(columns=rename_map)

    out = base.merge(ann, left_on="site_id", right_on="_site_id", how="left")
    out = out.drop(columns=["_site_id"])
    return out


def load_model(model_dir: str, cache_dir: str, checkpoint: Optional[str], device: torch.device) -> Tuple[BiCrossAttentionNet, str]:
    from model_bi_xattn_v4 import BiCrossAttentionNet

    cache_info = load_json(os.path.join(cache_dir, "cache_info.json"))
    ckpt = checkpoint or os.path.join(model_dir, f"{DEFAULT_FINAL_CKPT_PHASE}_best.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    model = BiCrossAttentionNet(cache_info["n_expr"], cache_info["n_site"], cache_info["n_cond"]).to(device)
    model.load_state_dict(torch_load_state(ckpt, device))
    model.eval()
    return model, ckpt


def choose_expr_indices(
    expr_keep: Sequence[str],
    candidate_expr_file: Optional[str],
    max_expr: Optional[int],
) -> Tuple[np.ndarray, List[str]]:
    expr_keep = list(map(str, expr_keep))
    expr_to_idx = {e: i for i, e in enumerate(expr_keep)}

    if candidate_expr_file is None:
        chosen = expr_keep
    else:
        chosen_raw = pd.read_csv(candidate_expr_file, header=None)[0].astype(str).str.strip().tolist()
        chosen = [e for e in chosen_raw if e in expr_to_idx]
        missing = [e for e in chosen_raw if e not in expr_to_idx]
        if missing:
            print(f"[WARN] {len(missing)} candidate expr IDs were not found in expr_keep and will be skipped.")

    if max_expr is not None:
        chosen = chosen[:max_expr]

    idx = np.asarray([expr_to_idx[e] for e in chosen], dtype=np.int64)
    return idx, chosen


def predict_a_from_e(model: BiCrossAttentionNet,
                     xe: torch.Tensor,
                     a_valid_eval: torch.Tensor,
                     cond_id: torch.Tensor) -> torch.Tensor:
    import torch

    xa_in = torch.zeros((xe.shape[0], a_valid_eval.shape[1]), dtype=xe.dtype, device=xe.device)
    mE = torch.zeros_like(xe)
    mA = a_valid_eval.float()
    with torch.no_grad():
        _, _, pred_a_ratio = model(xe, xa_in, mE, mA, cond_id)
    return pred_a_ratio


def make_perturbation_targets(
    base_vals: torch.Tensor,
    mode: str,
    ko_value: float,
) -> torch.Tensor:
    import torch

    if mode == "ko_like":
        return torch.full_like(base_vals, float(ko_value))
    if mode == "set_to_mean":
        return torch.zeros_like(base_vals)
    if mode == "minus_sd":
        return base_vals - 1.0
    raise ValueError(f"unknown mode: {mode}")


def compute_beta_matrix(
    model: BiCrossAttentionNet,
    cache_dir: str,
    sample_indices: np.ndarray,
    mode: str,
    ko_value: float,
    device: torch.device,
    sample_batch_size: int,
    gene_chunk_size: int,
    expr_indices: np.ndarray,
    subset_label: str,
) -> Tuple[np.ndarray, np.ndarray, int]:
    import torch

    cache_info = load_json(os.path.join(cache_dir, "cache_info.json"))
    n = int(cache_info["n"])
    n_expr = int(cache_info["n_expr"])
    n_site = int(cache_info["n_site"])

    xe_all = load_memmap_2d(os.path.join(cache_dir, "X_expr_z.dat"), (n, n_expr), DEFAULT_DTYPE)
    a_valid_all = load_memmap_2d(os.path.join(cache_dir, "A_valid_eval.dat"), (n, n_site), DEFAULT_DTYPE)
    cond_id_all = np.load(os.path.join(cache_dir, "cond_id.npy"))

    numer = np.zeros((len(expr_indices), n_site), dtype=np.float64)
    denom = np.zeros((len(expr_indices), n_site), dtype=np.float64)
    site_valid_counts = np.zeros(n_site, dtype=np.int64)

    total_batches = math.ceil(len(sample_indices) / sample_batch_size)
    print(
        f"[INFO] computing beta matrix | subset={subset_label} | mode={mode} | "
        f"samples={len(sample_indices)} | expr={len(expr_indices)} | sites={n_site}"
    )

    for batch_no, start in enumerate(range(0, len(sample_indices), sample_batch_size), start=1):
        rows = sample_indices[start:start + sample_batch_size]

        xe_np = np.asarray(xe_all[rows], dtype=np.float32)
        a_valid_np = np.asarray(a_valid_all[rows], dtype=np.float32)
        cid_np = np.asarray(cond_id_all[rows], dtype=np.int64)
        site_valid_counts += (a_valid_np > 0).sum(axis=0).astype(np.int64)

        xe = torch.from_numpy(xe_np).to(device)
        a_valid = torch.from_numpy(a_valid_np).to(device)
        cid = torch.from_numpy(cid_np).to(device)

        base_pred = predict_a_from_e(model, xe, a_valid, cid).detach()

        for chunk_no, g_start in enumerate(range(0, len(expr_indices), gene_chunk_size), start=1):
            g_end = min(g_start + gene_chunk_size, len(expr_indices))
            chunk_idx_np = expr_indices[g_start:g_end]
            chunk_idx_t = torch.as_tensor(chunk_idx_np, dtype=torch.long, device=device)
            k = len(chunk_idx_np)
            b = xe.shape[0]

            xe_rep = xe.repeat_interleave(k, dim=0)
            a_valid_rep = a_valid.repeat_interleave(k, dim=0)
            cid_rep = cid.repeat_interleave(k, dim=0)

            base_vals = xe[:, chunk_idx_t]
            target_vals = make_perturbation_targets(base_vals, mode, ko_value)
            delta_x = target_vals - base_vals

            row_idx = torch.arange(b * k, device=device)
            col_idx = chunk_idx_t.repeat(b)
            xe_rep[row_idx, col_idx] = target_vals.reshape(-1)

            pred_pert = predict_a_from_e(model, xe_rep, a_valid_rep, cid_rep)
            delta_y = pred_pert.view(b, k, n_site) - base_pred.unsqueeze(1)

            valid_for_site = (a_valid > 0).to(dtype=delta_x.dtype)
            numer[g_start:g_end] += torch.einsum(
                "bk,bks,bs->ks", delta_x, delta_y, valid_for_site
            ).cpu().numpy().astype(np.float64)
            denom[g_start:g_end] += torch.einsum(
                "bk,bs->ks", delta_x ** 2, valid_for_site
            ).cpu().numpy().astype(np.float64)

            del xe_rep, a_valid_rep, cid_rep, base_vals, target_vals, delta_x, pred_pert, delta_y

        if batch_no == 1 or batch_no == total_batches or batch_no % 10 == 0:
            print(f"[INFO] sample batch {batch_no}/{total_batches} finished")

    beta = np.divide(
        numer,
        denom,
        out=np.full_like(numer, np.nan),
        where=denom > 0,
    )
    return beta.astype(np.float32), site_valid_counts, len(sample_indices)


def prefix_selected_columns(df: pd.DataFrame, prefix: str, cols: Sequence[str]) -> pd.DataFrame:
    picked = [c for c in cols if c in df.columns]
    out = df[picked].copy()
    return out.rename(columns={c: f"{prefix}{c}" for c in picked})


def summarize_step1(
    beta: np.ndarray,
    expr_meta: pd.DataFrame,
    site_valid_counts: np.ndarray,
    n_samples: int,
    effective_min_site_valid_count: int,
    min_valid_fraction: float,
) -> pd.DataFrame:
    site_mask = site_valid_counts >= int(effective_min_site_valid_count)
    if not np.any(site_mask):
        raise ValueError("No sites remain after effective site-valid filtering.")

    beta_use = beta[:, site_mask]
    abs_beta_use = np.abs(beta_use)

    summary = expr_meta.copy()
    summary["n_sites_considered"] = int(site_mask.sum())
    summary["effective_min_site_valid_count"] = int(effective_min_site_valid_count)
    summary["min_valid_fraction_threshold"] = float(min_valid_fraction)
    summary["mean_beta"] = beta_use.mean(axis=1).astype(np.float64)
    summary["mean_abs_beta"] = abs_beta_use.mean(axis=1).astype(np.float64)
    summary["median_abs_beta"] = np.median(abs_beta_use, axis=1).astype(np.float64)
    summary["max_abs_beta"] = abs_beta_use.max(axis=1).astype(np.float64)
    summary["q95_abs_beta"] = np.quantile(abs_beta_use, 0.95, axis=1).astype(np.float64)
    summary = summary.sort_values(
        ["mean_abs_beta", "max_abs_beta", "expr_model_idx"],
        ascending=[False, False, True]
    ).reset_index(drop=True)
    summary["rank_by_mean_abs_beta"] = np.arange(1, len(summary) + 1, dtype=np.int64)
    return summary


def build_step2_tables(
    beta: np.ndarray,
    top_e_df: pd.DataFrame,
    site_meta: pd.DataFrame,
    site_valid_counts: np.ndarray,
    n_samples: int,
    effective_min_site_valid_count: int,
    min_valid_fraction: float,
    top_i_per_e: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    valid_site_mask = site_valid_counts >= int(effective_min_site_valid_count)
    long_parts: List[pd.DataFrame] = []
    top_parts: List[pd.DataFrame] = []
    gene_long_parts: List[pd.DataFrame] = []
    gene_top_parts: List[pd.DataFrame] = []

    e_cols = [
        "rank_by_mean_abs_beta", "expr_model_idx", "expr_feature_id", "expr_feature_num",
        "expr_gene_id", "expr_gene_name", "mean_beta", "mean_abs_beta", "median_abs_beta",
        "max_abs_beta", "q95_abs_beta",
    ] + [c for c in top_e_df.columns if c.startswith("expr_ann__")]

    for _, e_row in top_e_df.iterrows():
        e_idx = int(e_row["expr_model_idx"])
        site_df = site_meta.copy()
        site_df["beta"] = beta[e_idx].astype(np.float64)
        site_df["abs_beta"] = np.abs(beta[e_idx]).astype(np.float64)
        site_df["n_valid_eval_samples"] = site_valid_counts.astype(np.int64)
        site_df["valid_eval_fraction"] = site_df["n_valid_eval_samples"] / max(float(n_samples), 1.0)
        site_df["effective_min_site_valid_count"] = int(effective_min_site_valid_count)
        site_df["min_valid_fraction_threshold"] = float(min_valid_fraction)
        site_df["passes_effective_site_filter"] = valid_site_mask.astype(bool)

        if effective_min_site_valid_count > 0:
            site_df = site_df.loc[site_df["passes_effective_site_filter"]].copy()

        site_df = site_df.sort_values(
            ["abs_beta", "beta", "site_model_idx"],
            ascending=[False, False, True]
        ).reset_index(drop=True)
        site_df["site_rank_within_expr"] = np.arange(1, len(site_df) + 1, dtype=np.int64)
        for col in e_cols:
            if col in e_row.index:
                site_df[f"e_{col}"] = e_row[col]

        long_parts.append(site_df)
        top_parts.append(site_df.head(top_i_per_e).copy())

        gene_df = summarize_unique_target_genes(site_df, top_i_per_e=top_i_per_e)
        gene_long_parts.append(gene_df)
        gene_top_parts.append(gene_df.head(top_i_per_e).copy())

    full_df = pd.concat(long_parts, axis=0, ignore_index=True) if long_parts else pd.DataFrame()
    top_df = pd.concat(top_parts, axis=0, ignore_index=True) if top_parts else pd.DataFrame()
    gene_full_df = pd.concat(gene_long_parts, axis=0, ignore_index=True) if gene_long_parts else pd.DataFrame()
    gene_top_df = pd.concat(gene_top_parts, axis=0, ignore_index=True) if gene_top_parts else pd.DataFrame()
    return full_df, top_df, gene_full_df, gene_top_df


def summarize_unique_target_genes(site_df: pd.DataFrame, top_i_per_e: int) -> pd.DataFrame:
    if site_df.empty:
        return site_df.copy()

    df = site_df.copy()
    gene_id = df["site_gene_id"].astype("string") if "site_gene_id" in df.columns else pd.Series(pd.NA, index=df.index, dtype="string")
    gene_name = df["site_gene_name"].astype("string") if "site_gene_name" in df.columns else pd.Series(pd.NA, index=df.index, dtype="string")
    site_label = df["site_label"].astype("string") if "site_label" in df.columns else df["site_id"].astype("string")

    df["target_gene_key"] = gene_id.fillna("")
    empty_key = df["target_gene_key"].eq("")
    df.loc[empty_key, "target_gene_key"] = gene_name.fillna("")[empty_key]
    empty_key = df["target_gene_key"].eq("")
    df.loc[empty_key, "target_gene_key"] = site_label.fillna("")[empty_key]
    df["target_gene_key"] = df["target_gene_key"].astype(str)

    df = df.sort_values(["abs_beta", "beta", "site_model_idx"], ascending=[False, False, True]).reset_index(drop=True)
    top_site_per_gene = df.groupby("target_gene_key", as_index=False).head(1).copy()

    agg = (
        df.groupby("target_gene_key", as_index=False)
        .agg(
            target_gene_id=("site_gene_id", "first"),
            target_gene_name=("site_gene_name", "first"),
            target_n_sites=("site_id", "size"),
            target_mean_beta=("beta", "mean"),
            target_mean_abs_beta=("abs_beta", "mean"),
            target_median_abs_beta=("abs_beta", "median"),
            target_max_abs_beta=("abs_beta", "max"),
            target_q95_abs_beta=("abs_beta", lambda x: float(np.quantile(np.asarray(x, dtype=np.float64), 0.95))),
            target_max_valid_eval_fraction=("valid_eval_fraction", "max"),
            target_mean_valid_eval_fraction=("valid_eval_fraction", "mean"),
        )
    )

    top_cols = [
        "target_gene_key", "site_id", "site_label", "site_gene_id", "site_gene_name",
        "site_chrom", "site_position", "site_end", "site_strand", "site_region",
        "site_transcript_id", "site_rank_within_expr", "beta", "abs_beta",
        "n_valid_eval_samples", "valid_eval_fraction",
    ] + [c for c in top_site_per_gene.columns if c.startswith("site_ann__") or c.startswith("e_")]
    top_cols = [c for c in top_cols if c in top_site_per_gene.columns]
    top_site = top_site_per_gene[top_cols].copy().rename(columns={
        "site_id": "top_site_id",
        "site_label": "top_site_label",
        "site_gene_id": "top_site_gene_id",
        "site_gene_name": "top_site_gene_name",
        "site_chrom": "top_site_chrom",
        "site_position": "top_site_position",
        "site_end": "top_site_end",
        "site_strand": "top_site_strand",
        "site_region": "top_site_region",
        "site_transcript_id": "top_site_transcript_id",
        "site_rank_within_expr": "top_site_rank_within_expr",
        "beta": "top_site_beta",
        "abs_beta": "top_site_abs_beta",
        "n_valid_eval_samples": "top_site_n_valid_eval_samples",
        "valid_eval_fraction": "top_site_valid_eval_fraction",
    })

    out = agg.merge(top_site, on="target_gene_key", how="left")
    out = out.sort_values(
        ["target_max_abs_beta", "target_mean_abs_beta", "target_gene_key"],
        ascending=[False, False, True]
    ).reset_index(drop=True)
    out["target_gene_rank_within_expr"] = np.arange(1, len(out) + 1, dtype=np.int64)
    return out


def save_gene_lists(top_e_df: pd.DataFrame, out_dir: str) -> None:
    gene_name_col = "expr_gene_name" if "expr_gene_name" in top_e_df.columns else None
    gene_id_col = "expr_gene_id" if "expr_gene_id" in top_e_df.columns else None

    if gene_name_col is not None:
        vals = top_e_df[gene_name_col].dropna().astype(str)
        vals = [v for v in vals.tolist() if v and v.lower() != "nan"]
        if vals:
            with open(os.path.join(out_dir, "topE_gene_names.txt"), "w") as f:
                f.write("\n".join(vals) + "\n")

    if gene_id_col is not None:
        vals = top_e_df[gene_id_col].dropna().astype(str)
        vals = [v for v in vals.tolist() if v and v.lower() != "nan"]
        if vals:
            with open(os.path.join(out_dir, "topE_gene_ids.txt"), "w") as f:
                f.write("\n".join(vals) + "\n")


def main() -> None:
    args = parse_args()
    import torch

    ensure_dir(args.out_dir)
    meta_dir = os.path.join(args.out_dir, "metadata")
    table_dir = os.path.join(args.out_dir, "tables")
    beta_dir = os.path.join(args.out_dir, "beta")
    ensure_dir(meta_dir)
    ensure_dir(table_dir)
    ensure_dir(beta_dir)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    source_filters = parse_filter_values(args.source)
    tissue_filters = parse_filter_values(args.tissue)
    project_filters = parse_filter_values(args.project)

    expr_keep = load_selected_expr(args.split_dir)
    site_keep = load_selected_sites(args.split_dir)
    expr_indices, chosen_expr_ids = choose_expr_indices(expr_keep, args.candidate_expr_file, args.max_expr)
    meta_full = load_full_sample_meta(args.split_dir)
    split_idx = np.load(os.path.join(args.split_dir, f"idx_{args.split}.npy"))
    sample_indices, sample_meta_sub, used_filters = apply_sample_filters(
        meta_full=meta_full,
        split_idx=split_idx,
        source_filters=source_filters,
        tissue_filters=tissue_filters,
        project_filters=project_filters,
    )
    if len(sample_indices) == 0:
        raise ValueError("No samples remain after applying source/tissue/project filters.")

    expr_meta_all = load_expr_annotations(args.map_expr, expr_keep)
    site_meta = load_site_annotations(args.map_edit, site_keep)
    expr_meta_sel = expr_meta_all.set_index("expr_feature_id").loc[chosen_expr_ids].reset_index()

    expr_meta_all.to_csv(os.path.join(meta_dir, "expr_features_selected_all.tsv"), sep="\t", index=False)
    site_meta.to_csv(os.path.join(meta_dir, "editing_sites_selected_all.tsv"), sep="\t", index=False)
    expr_meta_sel.to_csv(os.path.join(meta_dir, "expr_features_in_analysis.tsv"), sep="\t", index=False)
    sample_meta_sub.to_csv(os.path.join(meta_dir, f"sample_subset.{args.split}.tsv"), sep="\t", index=False)

    model, ckpt_path = load_model(args.model_dir, args.cache_dir, args.checkpoint, device)
    beta, site_valid_counts, n_samples = compute_beta_matrix(
        model=model,
        cache_dir=args.cache_dir,
        sample_indices=sample_indices,
        mode=args.mode,
        ko_value=args.ko_value,
        device=device,
        sample_batch_size=args.sample_batch_size,
        gene_chunk_size=args.gene_chunk_size,
        expr_indices=expr_indices,
        subset_label=f"{args.split}|source={source_filters}|tissue={tissue_filters}|project={project_filters}",
    )
    effective_min_site_valid_count = compute_effective_min_site_valid_count(
        n_samples=n_samples,
        min_site_valid_count=args.min_site_valid_count,
        min_valid_fraction=args.min_valid_fraction,
    )

    beta_fp = os.path.join(beta_dir, f"beta_matrix.{args.mode}.{args.split}.npy")
    np.save(beta_fp, beta)
    np.save(os.path.join(beta_dir, f"site_valid_eval_counts.{args.split}.npy"), site_valid_counts)

    summary = summarize_step1(
        beta=beta,
        expr_meta=expr_meta_sel,
        site_valid_counts=site_valid_counts,
        n_samples=n_samples,
        effective_min_site_valid_count=effective_min_site_valid_count,
        min_valid_fraction=args.min_valid_fraction,
    )
    top_e_df = summary.head(args.top_e).copy()
    top_e_for_sites_df = summary.head(args.top_e_for_sites).copy()

    save_xlsx(summary, os.path.join(table_dir, f"step1_all_E_ranked.{args.mode}.{args.split}.xlsx"))
    save_xlsx(top_e_df, os.path.join(table_dir, f"step1_top{args.top_e}_E.{args.mode}.{args.split}.xlsx"))

    save_gene_lists(top_e_df, table_dir)

    full_sites_df, top_sites_df, full_target_gene_df, top_target_gene_df = build_step2_tables(
        beta=beta,
        top_e_df=top_e_for_sites_df,
        site_meta=site_meta,
        site_valid_counts=site_valid_counts,
        n_samples=n_samples,
        effective_min_site_valid_count=effective_min_site_valid_count,
        min_valid_fraction=args.min_valid_fraction,
        top_i_per_e=args.top_i_per_e,
    )

    save_xlsx(
        full_sites_df,
        os.path.join(table_dir, f"step2_top{args.top_e_for_sites}_E_all_I_ranked.{args.mode}.{args.split}.xlsx"),
    )
    save_xlsx(
        top_sites_df,
        os.path.join(table_dir,
                     f"step2_top{args.top_e_for_sites}_E_top{args.top_i_per_e}_I.{args.mode}.{args.split}.xlsx"),
    )
    save_xlsx(
        full_target_gene_df,
        os.path.join(table_dir,
                     f"step2_top{args.top_e_for_sites}_E_all_target_genes_ranked.{args.mode}.{args.split}.xlsx"),
    )
    save_xlsx(
        top_target_gene_df,
        os.path.join(table_dir,
                     f"step2_top{args.top_e_for_sites}_E_top{args.top_i_per_e}_target_genes.{args.mode}.{args.split}.xlsx"),
    )

    split_info_path = os.path.join(args.split_dir, "split_info.json")
    split_context_info = load_json(split_info_path) if os.path.exists(split_info_path) else {}

    run_info = {
        "split": args.split,
        "source_filters": source_filters,
        "tissue_filters": tissue_filters,
        "project_filters": project_filters,
        "used_filters": used_filters,
        "mode": args.mode,
        "ko_value": args.ko_value,
        "device_used": str(device),
        "checkpoint": ckpt_path,
        "cache_dir": args.cache_dir,
        "split_dir": args.split_dir,
        "map_expr": args.map_expr,
        "map_edit": args.map_edit,
        "neural_context_mode": split_context_info.get("neural_context_mode", "manuscript"),
        "neural_condition_fields": split_context_info.get(
            "neural_condition_fields", ["source", "tumor_or_disease"]
        ),
        "downstream_grouping_field": DEFAULT_DOWNSTREAM_GROUPING_FIELD,
        "n_expr_total": int(len(expr_keep)),
        "n_expr_analyzed": int(len(expr_indices)),
        "n_site_total": int(len(site_keep)),
        "n_samples_in_split": int(n_samples),
        "effective_min_site_valid_count": int(effective_min_site_valid_count),
        "sample_batch_size": int(args.sample_batch_size),
        "gene_chunk_size": int(args.gene_chunk_size),
        "min_site_valid_count": int(args.min_site_valid_count),
        "min_valid_fraction": float(args.min_valid_fraction),
        "top_e": int(args.top_e),
        "top_e_for_sites": int(args.top_e_for_sites),
        "top_i_per_e": int(args.top_i_per_e),
        "beta_matrix_path": beta_fp,
    }
    with open(os.path.join(args.out_dir, "run_info.json"), "w") as f:
        json.dump(run_info, f, indent=2)

    print(f"[DONE] beta matrix saved to: {beta_fp}")
    print(f"[DONE] Step 1 ranking saved to: {os.path.join(table_dir, f'step1_all_E_ranked.{args.mode}.{args.split}.tsv')}")
    print(f"[DONE] Step 2 site export saved to: {os.path.join(table_dir, f'step2_top{args.top_e_for_sites}_E_top{args.top_i_per_e}_I.{args.mode}.{args.split}.tsv')}")
    print(f"[DONE] Step 2 target-gene export saved to: {os.path.join(table_dir, f'step2_top{args.top_e_for_sites}_E_top{args.top_i_per_e}_target_genes.{args.mode}.{args.split}.tsv')}")


if __name__ == "__main__":
    main()
