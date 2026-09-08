#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import re
import json
import argparse
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# =========================================================
# allow import from parent dir
# =========================================================
CUR_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CUR_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from config_bi_xattn_v4 import *
from data_bi_v4 import BiDataset
from model_bi_xattn_v4 import BiCrossAttentionNet


# =========================================================
# utils
# =========================================================
def _upper(x):
    return str(x).strip().upper()


def set_torch():
    torch.set_grad_enabled(False)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True


def save_tsv(df: pd.DataFrame, fp: str):
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    compression = "gzip" if fp.endswith(".gz") else None
    df.to_csv(fp, sep="\t", index=False, compression=compression)


def load_cache_info():
    fp = os.path.join(CACHE_DIR, "cache_info.json")
    if not os.path.exists(fp):
        raise FileNotFoundError(f"Missing cache_info.json: {fp}")
    with open(fp, "r") as f:
        return json.load(f)


def load_model(ckpt: str, device: torch.device):
    ci = load_cache_info()
    n_expr = int(ci["n_expr"])
    n_site = int(ci["n_site"])
    n_cond = int(ci["n_cond"])

    model = BiCrossAttentionNet(n_expr, n_site, n_cond).to(device)
    try:
        sd = torch.load(ckpt, map_location=device, weights_only=True)
    except TypeError:
        sd = torch.load(ckpt, map_location=device)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def build_loader(split: str, batch_size: int, num_workers: int):
    ds = BiDataset(split)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=PIN_MEMORY,
        drop_last=False,
    )
    return ds, dl


def load_feature_maps():
    expr_keep_fp = os.path.join(SPLIT_DIR, "expr_keep.txt")
    site_keep_fp = os.path.join(SPLIT_DIR, "site_keep.txt")

    if not os.path.exists(expr_keep_fp):
        raise FileNotFoundError(f"Missing: {expr_keep_fp}")
    if not os.path.exists(site_keep_fp):
        raise FileNotFoundError(f"Missing: {site_keep_fp}")

    expr_keep = pd.read_csv(expr_keep_fp, header=None)[0].astype(str).str.strip().tolist()
    site_keep = pd.read_csv(site_keep_fp, header=None)[0].astype(int).tolist()

    me = pd.read_csv(MAP_EXPR, sep="\t")
    if "feature_id" not in me.columns or "gene_name" not in me.columns:
        raise ValueError("MAP_EXPR must contain columns: feature_id, gene_name")
    me["feature_id"] = me["feature_id"].astype(str).str.strip()
    me["gene_name"] = me["gene_name"].astype(str).str.strip()
    expr2gene = dict(zip(me["feature_id"], me["gene_name"]))

    genes = []
    for i, fid in enumerate(expr_keep):
        genes.append({
            "idx": int(i),
            "fid": str(fid),
            "name": _upper(expr2gene.get(fid, fid)),
        })

    md = pd.read_csv(MAP_EDIT, sep="\t")
    if "feature_id" not in md.columns or "gene_name" not in md.columns:
        raise ValueError("MAP_EDIT must contain columns: feature_id, gene_name")
    md["feature_id"] = md["feature_id"].astype(str).str.strip()
    md["gene_name"] = md["gene_name"].astype(str).str.strip()

    pat = re.compile(r"^edi(\d+)_A$", re.I)
    site2gene = {}
    for _, row in md.iterrows():
        m = pat.match(str(row["feature_id"]))
        if m:
            site2gene[int(m.group(1))] = _upper(row["gene_name"])

    return genes, site_keep, site2gene


def load_meta_for_split(split: str):
    meta = pd.read_csv(os.path.join(SPLIT_DIR, "sample_meta.tsv"), sep="\t")
    idx = np.load(os.path.join(SPLIT_DIR, f"idx_{split}.npy"))
    meta = meta.iloc[idx].reset_index(drop=True).copy()

    for c in ["source", "project", "tissue"]:
        if c not in meta.columns:
            meta[c] = "NA"
        meta[c] = meta[c].astype(str).fillna("NA")

    return meta


def build_groups(meta: pd.DataFrame, group_mode: str):
    groups = []

    def _append_group(group_name, source, dataset, project, tissue, mask):
        groups.append({
            "group_name": str(group_name),
            "source": str(source),
            "dataset": str(dataset),
            "project": str(project),
            "tissue": str(tissue),
            "mask": np.asarray(mask, dtype=bool),
        })

    if group_mode == "all":
        _append_group("ALL", "ALL", "ALL", "ALL", "ALL", np.ones(len(meta), dtype=bool))
        return groups

    if group_mode in ["dataset", "source"]:
        for src in sorted(meta["source"].astype(str).unique().tolist()):
            mask = (meta["source"].astype(str).values == src)
            _append_group(src, src, src, "ALL", "ALL", mask)
        return groups

    if group_mode == "project":
        for proj in sorted(meta["project"].astype(str).unique().tolist()):
            mask = (meta["project"].astype(str).values == proj)
            sub = meta.loc[mask].iloc[0]
            _append_group(proj, "MIXED", "MIXED", sub["project"], "ALL", mask)
        return groups

    if group_mode == "tissue":
        for tissue in sorted(meta["tissue"].astype(str).unique().tolist()):
            mask = (meta["tissue"].astype(str).values == tissue)
            sub = meta.loc[mask].iloc[0]
            _append_group(tissue, "MIXED", "MIXED", "ALL", sub["tissue"], mask)
        return groups

    if group_mode == "source_project":
        key = meta["source"].astype(str) + "__" + meta["project"].astype(str)
        for g in sorted(key.unique().tolist()):
            mask = (key.values == g)
            sub = meta.loc[mask].iloc[0]
            _append_group(g, sub["source"], sub["source"], sub["project"], "ALL", mask)
        return groups

    raise ValueError(f"Unknown group_mode: {group_mode}")


def load_gene_file(path: str, column: str) -> List[str]:
    """Read a named gene column from a TSV/CSV file or a one-column text file."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    try:
        table = pd.read_csv(path, sep=None, engine="python", dtype=str)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Gene file is empty: {path}") from exc

    if column in table.columns:
        values = table[column]
    elif table.shape[1] == 1:
        values = table.iloc[:, 0]
    else:
        raise ValueError(
            f"Gene file {path} does not contain column {column!r}; "
            f"available columns: {list(table.columns)}"
        )

    return [str(x).strip() for x in values.dropna() if str(x).strip()]


def choose_genes(
    genes: List[Dict],
    gene_list: Optional[str],
    gene_file: Optional[str],
    gene_file_column: str,
    limit_genes: int,
):
    out = genes
    requested: List[str] = []
    if gene_list:
        requested.extend(x for x in gene_list.split(",") if str(x).strip())
    if gene_file:
        requested.extend(load_gene_file(gene_file, gene_file_column))

    if requested:
        wanted = {_upper(x) for x in requested}
        out = [g for g in out if _upper(g["name"]) in wanted]
    if limit_genes > 0:
        out = out[:limit_genes]
    return out


# =========================================================
# perturbation
# =========================================================
def get_perturbed_expression(xe: torch.Tensor, gene_idx: int, perturb_mode: str, z_shift: float):
    """
    dE = E_perturbed - E_baseline

    beta = sum(dE * dA) / sum(dE^2)
    dA   = A_perturbed - A_baseline

    beta > 0 : expression increase -> predicted editing increase
    beta < 0 : expression increase -> predicted editing decrease
    """
    xe_p = xe.clone()
    x0 = xe[:, gene_idx]

    if perturb_mode == "knockout":
        target = torch.full_like(x0, -10.0)
        xe_p[:, gene_idx] = target
        dE = target - x0
        return xe_p, dE

    if perturb_mode == "mean":
        target = torch.zeros_like(x0)
        xe_p[:, gene_idx] = target
        dE = target - x0
        return xe_p, dE

    if perturb_mode == "z_shift":
        xe_p[:, gene_idx] = x0 + float(z_shift)
        dE = xe_p[:, gene_idx] - x0
        return xe_p, dE

    raise ValueError(f"Unknown perturb_mode: {perturb_mode}")


# =========================================================
# prediction
# =========================================================
@torch.inference_mode()
def predict_metric(model, xe, xa, a_valid, cid, metric: str):
    xa_zero = torch.zeros_like(xa)
    mE = torch.zeros_like(xe)
    mA = a_valid.float()

    _, pred_a_logit, pred_a_ratio = model(xe, xa_zero, mE, mA, cid)

    if metric == "ratio":
        return pred_a_ratio
    if metric == "logit":
        return pred_a_logit
    raise ValueError(f"Unknown metric: {metric}")


# =========================================================
# combo dataset
# =========================================================
class ComboDataset(Dataset):
    def __init__(self, parts):
        self.parts = parts
        self.lens = [len(x) for x in parts]
        self.cum = np.cumsum([0] + self.lens)

    def __len__(self):
        return int(sum(self.lens))

    def __getitem__(self, idx):
        idx = int(idx)
        for k in range(len(self.parts)):
            if self.cum[k] <= idx < self.cum[k + 1]:
                return self.parts[k][idx - self.cum[k]]
        raise IndexError(idx)


# =========================================================
# scan
# =========================================================
@torch.inference_mode()
def scan_all_genes(
    model,
    loader,
    genes,
    sites,
    site2gene,
    groups,
    metric: str,
    perturb_mode: str,
    z_shift: float,
    topA: int,
    device: torch.device,
    change_eps: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows_full = []
    rows_top = []
    rows_gene = []

    n_sites = len(sites)
    group_masks_cpu = [torch.tensor(grp["mask"], dtype=torch.bool) for grp in groups]

    out_mode = "znegone" if (perturb_mode == "z_shift" and float(z_shift) == -1.0) else perturb_mode

    for g in tqdm(genes, desc=f"genes ({metric}/{out_mode})"):
        # -------- per-group per-site accumulators --------
        num_by_group = [torch.zeros(n_sites, dtype=torch.float64, device=device) for _ in groups]
        den_by_group = [torch.zeros(n_sites, dtype=torch.float64, device=device) for _ in groups]

        site_valid_n_by_group = [torch.zeros(n_sites, dtype=torch.float64, device=device) for _ in groups]
        pred_base_sum_by_group = [torch.zeros(n_sites, dtype=torch.float64, device=device) for _ in groups]
        pred_pert_sum_by_group = [torch.zeros(n_sites, dtype=torch.float64, device=device) for _ in groups]
        delta_sum_by_group = [torch.zeros(n_sites, dtype=torch.float64, device=device) for _ in groups]
        abs_delta_sum_by_group = [torch.zeros(n_sites, dtype=torch.float64, device=device) for _ in groups]
        delta_sq_sum_by_group = [torch.zeros(n_sites, dtype=torch.float64, device=device) for _ in groups]
        pos_cnt_by_group = [torch.zeros(n_sites, dtype=torch.float64, device=device) for _ in groups]
        neg_cnt_by_group = [torch.zeros(n_sites, dtype=torch.float64, device=device) for _ in groups]
        changed_cnt_by_group = [torch.zeros(n_sites, dtype=torch.float64, device=device) for _ in groups]

        slope_sum_by_group = [torch.zeros(n_sites, dtype=torch.float64, device=device) for _ in groups]
        abs_slope_sum_by_group = [torch.zeros(n_sites, dtype=torch.float64, device=device) for _ in groups]
        slope_sq_sum_by_group = [torch.zeros(n_sites, dtype=torch.float64, device=device) for _ in groups]
        slope_valid_n_by_group = [torch.zeros(n_sites, dtype=torch.float64, device=device) for _ in groups]

        # -------- per-group global accumulators across all site-sample cells --------
        gene_valid_total = [torch.zeros(1, dtype=torch.float64, device=device) for _ in groups]
        gene_delta_sum = [torch.zeros(1, dtype=torch.float64, device=device) for _ in groups]
        gene_abs_delta_sum = [torch.zeros(1, dtype=torch.float64, device=device) for _ in groups]
        gene_delta_sq_sum = [torch.zeros(1, dtype=torch.float64, device=device) for _ in groups]
        gene_pos_cnt = [torch.zeros(1, dtype=torch.float64, device=device) for _ in groups]
        gene_neg_cnt = [torch.zeros(1, dtype=torch.float64, device=device) for _ in groups]
        gene_changed_cnt = [torch.zeros(1, dtype=torch.float64, device=device) for _ in groups]

        cursor = 0
        for batch in loader:
            # expected 12 items
            xe, xa, ye, ya_logit, ya_ratio, ya_cov, ya_A, ya_B, a_valid_tr, a_valid_ev, wA, cid = batch

            bsz = xe.shape[0]
            batch_slice = slice(cursor, cursor + bsz)

            xe = xe.to(device, non_blocking=True)
            xa = xa.to(device, non_blocking=True)
            a_valid_ev = a_valid_ev.to(device, non_blocking=True)
            cid = cid.to(device, non_blocking=True)

            pred_base = predict_metric(model, xe, xa, a_valid_ev, cid, metric)

            xe_p, dE = get_perturbed_expression(xe, g["idx"], perturb_mode, z_shift)
            pred_pert = predict_metric(model, xe_p, xa, a_valid_ev, cid, metric)

            dA = pred_pert - pred_base
            dE_col = dE.unsqueeze(1)
            dE2_col = (dE * dE).unsqueeze(1)

            valid = a_valid_ev.float()
            nonzero_e = (dE.abs() > 1e-12).float().unsqueeze(1)
            slope = dA / (dE_col + 1e-12)

            pos = (dA > change_eps).float()
            neg = (dA < -change_eps).float()
            changed = (dA.abs() > change_eps).float()

            for gi, grp in enumerate(groups):
                gmask_cpu = group_masks_cpu[gi][batch_slice]
                if not bool(gmask_cpu.any().item()):
                    continue

                gmask = gmask_cpu.to(device=device, non_blocking=True).unsqueeze(1).float()

                w = valid * gmask
                w_slope = w * nonzero_e

                num_by_group[gi] += (w * dE_col * dA).sum(dim=0, dtype=torch.float64)
                den_by_group[gi] += (w * dE2_col).sum(dim=0, dtype=torch.float64)

                site_valid_n_by_group[gi] += w.sum(dim=0, dtype=torch.float64)
                pred_base_sum_by_group[gi] += (w * pred_base).sum(dim=0, dtype=torch.float64)
                pred_pert_sum_by_group[gi] += (w * pred_pert).sum(dim=0, dtype=torch.float64)
                delta_sum_by_group[gi] += (w * dA).sum(dim=0, dtype=torch.float64)
                abs_delta_sum_by_group[gi] += (w * dA.abs()).sum(dim=0, dtype=torch.float64)
                delta_sq_sum_by_group[gi] += (w * dA * dA).sum(dim=0, dtype=torch.float64)
                pos_cnt_by_group[gi] += (w * pos).sum(dim=0, dtype=torch.float64)
                neg_cnt_by_group[gi] += (w * neg).sum(dim=0, dtype=torch.float64)
                changed_cnt_by_group[gi] += (w * changed).sum(dim=0, dtype=torch.float64)

                slope_sum_by_group[gi] += (w_slope * slope).sum(dim=0, dtype=torch.float64)
                abs_slope_sum_by_group[gi] += (w_slope * slope.abs()).sum(dim=0, dtype=torch.float64)
                slope_sq_sum_by_group[gi] += (w_slope * slope * slope).sum(dim=0, dtype=torch.float64)
                slope_valid_n_by_group[gi] += w_slope.sum(dim=0, dtype=torch.float64)

                # global effect over all valid site-sample cells
                gene_valid_total[gi] += w.sum(dtype=torch.float64)
                gene_delta_sum[gi] += (w * dA).sum(dtype=torch.float64)
                gene_abs_delta_sum[gi] += (w * dA.abs()).sum(dtype=torch.float64)
                gene_delta_sq_sum[gi] += (w * dA * dA).sum(dtype=torch.float64)
                gene_pos_cnt[gi] += (w * pos).sum(dtype=torch.float64)
                gene_neg_cnt[gi] += (w * neg).sum(dtype=torch.float64)
                gene_changed_cnt[gi] += (w * changed).sum(dtype=torch.float64)

            cursor += bsz

        # -------- finalize each group --------
        for gi, grp in enumerate(groups):
            group_n = int(np.sum(grp["mask"]))
            if group_n <= 0:
                continue

            site_valid_n = site_valid_n_by_group[gi].detach().cpu().numpy()
            den = den_by_group[gi].detach().cpu().numpy()
            num = num_by_group[gi].detach().cpu().numpy()

            beta = np.full(n_sites, np.nan, dtype=np.float64)
            ok_beta = den > 0
            beta[ok_beta] = num[ok_beta] / den[ok_beta]

            abs_beta = np.abs(beta)

            pred_base_mean = np.full(n_sites, np.nan, dtype=np.float64)
            pred_pert_mean = np.full(n_sites, np.nan, dtype=np.float64)
            mean_delta = np.full(n_sites, np.nan, dtype=np.float64)
            mean_abs_delta = np.full(n_sites, np.nan, dtype=np.float64)
            rms_delta = np.full(n_sites, np.nan, dtype=np.float64)
            frac_pos = np.full(n_sites, np.nan, dtype=np.float64)
            frac_neg = np.full(n_sites, np.nan, dtype=np.float64)
            frac_changed = np.full(n_sites, np.nan, dtype=np.float64)

            slope_mean = np.full(n_sites, np.nan, dtype=np.float64)
            slope_abs_mean = np.full(n_sites, np.nan, dtype=np.float64)
            slope_rms = np.full(n_sites, np.nan, dtype=np.float64)

            good_site = site_valid_n > 0
            if np.any(good_site):
                pb = pred_base_sum_by_group[gi].detach().cpu().numpy()
                pp = pred_pert_sum_by_group[gi].detach().cpu().numpy()
                ds = delta_sum_by_group[gi].detach().cpu().numpy()
                ads = abs_delta_sum_by_group[gi].detach().cpu().numpy()
                dss = delta_sq_sum_by_group[gi].detach().cpu().numpy()
                pc = pos_cnt_by_group[gi].detach().cpu().numpy()
                nc = neg_cnt_by_group[gi].detach().cpu().numpy()
                cc = changed_cnt_by_group[gi].detach().cpu().numpy()

                pred_base_mean[good_site] = pb[good_site] / site_valid_n[good_site]
                pred_pert_mean[good_site] = pp[good_site] / site_valid_n[good_site]
                mean_delta[good_site] = ds[good_site] / site_valid_n[good_site]
                mean_abs_delta[good_site] = ads[good_site] / site_valid_n[good_site]
                rms_delta[good_site] = np.sqrt(dss[good_site] / site_valid_n[good_site])
                frac_pos[good_site] = pc[good_site] / site_valid_n[good_site]
                frac_neg[good_site] = nc[good_site] / site_valid_n[good_site]
                frac_changed[good_site] = cc[good_site] / site_valid_n[good_site]

                sn = slope_valid_n_by_group[gi].detach().cpu().numpy()
                ssum = slope_sum_by_group[gi].detach().cpu().numpy()
                sasum = abs_slope_sum_by_group[gi].detach().cpu().numpy()
                s2sum = slope_sq_sum_by_group[gi].detach().cpu().numpy()

                good_slope = sn > 0
                slope_mean[good_slope] = ssum[good_slope] / sn[good_slope]
                slope_abs_mean[good_slope] = sasum[good_slope] / sn[good_slope]
                slope_rms[good_slope] = np.sqrt(s2sum[good_slope] / sn[good_slope])

            # full ranking by abs_beta among finite beta
            rank = np.full(n_sites, np.nan, dtype=np.float64)
            valid_rank = np.isfinite(abs_beta)
            if np.any(valid_rank):
                order = np.argsort(np.where(valid_rank, abs_beta, -np.inf))[::-1]
                order = order[valid_rank[order]]
                rank[order] = np.arange(1, len(order) + 1, dtype=np.float64)

            # full rows
            full_idx = np.where(good_site)[0]
            for i in full_idx:
                sid = int(sites[i])
                site_str = f"edi{sid}"
                rows_full.append({
                    "group_name": grp["group_name"],
                    "source": grp["source"],
                    "dataset": grp["dataset"],
                    "project": grp["project"],
                    "tissue": grp["tissue"],
                    "gene_name": g["name"],
                    "expr_fid": g["fid"],
                    "target_site": site_str,
                    "target_gene": site2gene.get(sid, site_str),
                    "site_valid_n": int(site_valid_n[i]),
                    "beta": float(beta[i]) if np.isfinite(beta[i]) else np.nan,
                    "abs_beta": float(abs_beta[i]) if np.isfinite(abs_beta[i]) else np.nan,
                    "rank": int(rank[i]) if np.isfinite(rank[i]) else np.nan,
                    "pred_base_mean": float(pred_base_mean[i]) if np.isfinite(pred_base_mean[i]) else np.nan,
                    "pred_pert_mean": float(pred_pert_mean[i]) if np.isfinite(pred_pert_mean[i]) else np.nan,
                    "mean_delta": float(mean_delta[i]) if np.isfinite(mean_delta[i]) else np.nan,
                    "mean_abs_delta": float(mean_abs_delta[i]) if np.isfinite(mean_abs_delta[i]) else np.nan,
                    "rms_delta": float(rms_delta[i]) if np.isfinite(rms_delta[i]) else np.nan,
                    "frac_pos": float(frac_pos[i]) if np.isfinite(frac_pos[i]) else np.nan,
                    "frac_neg": float(frac_neg[i]) if np.isfinite(frac_neg[i]) else np.nan,
                    "frac_changed": float(frac_changed[i]) if np.isfinite(frac_changed[i]) else np.nan,
                    "slope_mean": float(slope_mean[i]) if np.isfinite(slope_mean[i]) else np.nan,
                    "slope_abs_mean": float(slope_abs_mean[i]) if np.isfinite(slope_abs_mean[i]) else np.nan,
                    "slope_rms": float(slope_rms[i]) if np.isfinite(slope_rms[i]) else np.nan,
                    "metric": metric,
                    "perturb_mode": out_mode,
                    "group_n": int(group_n),
                    "change_eps": float(change_eps),
                })

            # top rows
            if topA > 0 and np.any(valid_rank):
                top_idx = order[:topA]
                for i in top_idx:
                    sid = int(sites[i])
                    site_str = f"edi{sid}"
                    rows_top.append({
                        "group_name": grp["group_name"],
                        "source": grp["source"],
                        "dataset": grp["dataset"],
                        "project": grp["project"],
                        "tissue": grp["tissue"],
                        "gene_name": g["name"],
                        "expr_fid": g["fid"],
                        "target_site": site_str,
                        "target_gene": site2gene.get(sid, site_str),
                        "site_valid_n": int(site_valid_n[i]),
                        "beta": float(beta[i]),
                        "abs_beta": float(abs_beta[i]),
                        "rank": int(rank[i]),
                        "pred_base_mean": float(pred_base_mean[i]) if np.isfinite(pred_base_mean[i]) else np.nan,
                        "pred_pert_mean": float(pred_pert_mean[i]) if np.isfinite(pred_pert_mean[i]) else np.nan,
                        "mean_delta": float(mean_delta[i]) if np.isfinite(mean_delta[i]) else np.nan,
                        "mean_abs_delta": float(mean_abs_delta[i]) if np.isfinite(mean_abs_delta[i]) else np.nan,
                        "rms_delta": float(rms_delta[i]) if np.isfinite(rms_delta[i]) else np.nan,
                        "frac_pos": float(frac_pos[i]) if np.isfinite(frac_pos[i]) else np.nan,
                        "frac_neg": float(frac_neg[i]) if np.isfinite(frac_neg[i]) else np.nan,
                        "frac_changed": float(frac_changed[i]) if np.isfinite(frac_changed[i]) else np.nan,
                        "slope_mean": float(slope_mean[i]) if np.isfinite(slope_mean[i]) else np.nan,
                        "slope_abs_mean": float(slope_abs_mean[i]) if np.isfinite(slope_abs_mean[i]) else np.nan,
                        "slope_rms": float(slope_rms[i]) if np.isfinite(slope_rms[i]) else np.nan,
                        "metric": metric,
                        "perturb_mode": out_mode,
                        "group_n": int(group_n),
                        "change_eps": float(change_eps),
                    })

            # gene-level summary
            total_valid = float(gene_valid_total[gi].item())
            mean_delta_global = np.nan
            mean_abs_delta_global = np.nan
            rms_delta_global = np.nan
            frac_pos_global = np.nan
            frac_neg_global = np.nan
            frac_changed_global = np.nan

            if total_valid > 0:
                mean_delta_global = float(gene_delta_sum[gi].item() / total_valid)
                mean_abs_delta_global = float(gene_abs_delta_sum[gi].item() / total_valid)
                rms_delta_global = float(np.sqrt(gene_delta_sq_sum[gi].item() / total_valid))
                frac_pos_global = float(gene_pos_cnt[gi].item() / total_valid)
                frac_neg_global = float(gene_neg_cnt[gi].item() / total_valid)
                frac_changed_global = float(gene_changed_cnt[gi].item() / total_valid)

            n_sites_with_valid = int(np.sum(good_site))
            n_sites_changed_ge_1pct = int(np.sum(np.nan_to_num(frac_changed, nan=0.0) >= 0.01))
            n_sites_changed_ge_5pct = int(np.sum(np.nan_to_num(frac_changed, nan=0.0) >= 0.05))
            n_sites_changed_ge_10pct = int(np.sum(np.nan_to_num(frac_changed, nan=0.0) >= 0.10))

            top1_site = ""
            top1_target_gene = ""
            top1_beta = np.nan
            top1_abs_beta = np.nan
            if np.any(valid_rank):
                i0 = order[0]
                sid0 = int(sites[i0])
                top1_site = f"edi{sid0}"
                top1_target_gene = site2gene.get(sid0, top1_site)
                top1_beta = float(beta[i0])
                top1_abs_beta = float(abs_beta[i0])

            rows_gene.append({
                "group_name": grp["group_name"],
                "source": grp["source"],
                "dataset": grp["dataset"],
                "project": grp["project"],
                "tissue": grp["tissue"],
                "gene_name": g["name"],
                "expr_fid": g["fid"],
                "metric": metric,
                "perturb_mode": out_mode,
                "group_n": int(group_n),
                "total_valid_cellsites": int(total_valid),
                "n_sites_with_valid": int(n_sites_with_valid),
                "mean_delta_global": mean_delta_global,
                "mean_abs_delta_global": mean_abs_delta_global,
                "rms_delta_global": rms_delta_global,
                "frac_pos_global": frac_pos_global,
                "frac_neg_global": frac_neg_global,
                "frac_changed_global": frac_changed_global,
                "n_sites_changed_ge_1pct": int(n_sites_changed_ge_1pct),
                "n_sites_changed_ge_5pct": int(n_sites_changed_ge_5pct),
                "n_sites_changed_ge_10pct": int(n_sites_changed_ge_10pct),
                "mean_abs_beta_allsites": float(np.nanmean(abs_beta)) if np.any(np.isfinite(abs_beta)) else np.nan,
                "max_abs_beta_allsites": float(np.nanmax(abs_beta)) if np.any(np.isfinite(abs_beta)) else np.nan,
                "top1_site": top1_site,
                "top1_target_gene": top1_target_gene,
                "top1_beta": top1_beta,
                "top1_abs_beta": top1_abs_beta,
                "change_eps": float(change_eps),
            })

    df_full = pd.DataFrame(rows_full)
    df_top = pd.DataFrame(rows_top)
    df_gene = pd.DataFrame(rows_gene)

    return df_full, df_top, df_gene


# =========================================================
# main
# =========================================================
def main(metric: str):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--outdir", required=True)

    ap.add_argument(
        "--row_split",
        default="test",
        choices=["all", "train", "val", "test"],
        help="Samples to perturb. Use test for manuscript-facing held-out analyses; all is descriptive only.",
    )
    ap.add_argument("--group_mode", default="all",
                    choices=["all", "source", "dataset", "project", "source_project", "tissue"])

    ap.add_argument("--perturb_mode", default="mean", choices=["knockout", "mean", "z_shift"])
    ap.add_argument("--z_shift", type=float, default=-1.0)

    ap.add_argument("--gene_list", default="", help="comma-separated gene names, e.g. ADAR,ADARB1,ADARB2")
    ap.add_argument(
        "--gene_file",
        default=None,
        help="Optional TSV/CSV or one-column text file containing expression-gene names.",
    )
    ap.add_argument(
        "--gene_file_column",
        default="gene_label",
        help="Gene-name column used with --gene_file (default: gene_label).",
    )
    ap.add_argument("--limit_genes", type=int, default=0)

    ap.add_argument("--topA", type=int, default=200, help="only for extra top output; full output is always saved")
    ap.add_argument("--change_eps", type=float, default=1e-6)

    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    set_torch()
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

    genes, sites, site2gene = load_feature_maps()
    genes = choose_genes(
        genes,
        args.gene_list,
        args.gene_file,
        args.gene_file_column,
        args.limit_genes,
    )
    if len(genes) == 0:
        raise RuntimeError("No genes selected after filtering.")

    model = load_model(args.ckpt, device)

    if args.row_split == "all":
        ds_parts = []
        meta_parts = []
        for sp in ["train", "val", "test"]:
            ds, _ = build_loader(sp, batch_size=args.batch_size, num_workers=args.num_workers)
            ds_parts.append(ds)
            meta_parts.append(load_meta_for_split(sp))

        combo = ComboDataset(ds_parts)
        loader = DataLoader(
            combo,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=PIN_MEMORY,
            drop_last=False,
        )
        meta = pd.concat(meta_parts, axis=0).reset_index(drop=True)
    else:
        _, loader = build_loader(args.row_split, batch_size=args.batch_size, num_workers=args.num_workers)
        meta = load_meta_for_split(args.row_split)

    groups = build_groups(meta, args.group_mode)

    df_full, df_top, df_gene = scan_all_genes(
        model=model,
        loader=loader,
        genes=genes,
        sites=sites,
        site2gene=site2gene,
        groups=groups,
        metric=metric,
        perturb_mode=args.perturb_mode,
        z_shift=args.z_shift,
        topA=args.topA,
        device=device,
        change_eps=args.change_eps,
    )

    os.makedirs(args.outdir, exist_ok=True)
    out_mode = "znegone" if (args.perturb_mode == "z_shift" and float(args.z_shift) == -1.0) else args.perturb_mode

    full_fp = os.path.join(args.outdir, f"perturb_{metric}_{out_mode}.full.tsv.gz")
    top_fp = os.path.join(args.outdir, f"perturb_{metric}_{out_mode}.top.tsv.gz")
    gene_fp = os.path.join(args.outdir, f"perturb_{metric}_{out_mode}.gene_summary.tsv.gz")

    save_tsv(df_full, full_fp)
    save_tsv(df_top, top_fp)
    save_tsv(df_gene, gene_fp)

    print("[DONE]")
    print("full :", full_fp, "rows =", len(df_full))
    print("top  :", top_fp, "rows =", len(df_top))
    print("gene :", gene_fp, "rows =", len(df_gene))

    if len(df_top) > 0:
        print("\n[TOP 10 rows]")
        show_cols = [
            "group_name", "gene_name", "target_site", "target_gene",
            "beta", "abs_beta", "rank", "mean_abs_delta", "frac_changed"
        ]
        print(df_top[show_cols].head(10).to_string(index=False))


if __name__ == "__main__":
    raise SystemExit("Use perturb_ratio_bi_v5.py or perturb_logit_bi_v5.py")
