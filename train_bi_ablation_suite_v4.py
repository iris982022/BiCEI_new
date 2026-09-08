

from __future__ import annotations

import argparse
import copy
import json
import os
import random
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

from config_bi_xattn_v4 import *
from data_bi_v4 import make_loaders
from evaluation_masks_bi_v4 import build_evaluation_inputs


# =========================================================
# helpers
# =========================================================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def corr_safe(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return np.nan
    a = a[m]
    b = b[m]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def safe_spearman(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return np.nan
    try:
        return float(spearmanr(a[m], b[m]).correlation)
    except Exception:
        return np.nan


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def torch_load_state(path: str, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


# =========================================================
# model
# =========================================================
class VecEncoder(nn.Module):
    def __init__(self, n_in, hidden, dropout=0.1):
        super().__init__()
        self.x_proj = nn.Linear(n_in, hidden)
        self.m_proj = nn.Linear(n_in, hidden)
        self.net = nn.Sequential(
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
        )

    def forward(self, x, mask):
        h = self.x_proj(x) + self.m_proj(mask)
        return self.net(h)


class TokenProjector(nn.Module):
    def __init__(self, hidden_in, n_tokens, d_model, dropout=0.1):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.fc = nn.Sequential(
            nn.Linear(hidden_in, n_tokens * d_model),
            nn.GELU(),
            nn.LayerNorm(n_tokens * d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h):
        z = self.fc(h)
        return z.view(h.shape[0], self.n_tokens, self.d_model)


class FFN(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return self.norm(x + self.net(x))


class AttnResidual(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v):
        out, _ = self.attn(q, k, v, need_weights=False)
        return self.norm(q + self.drop(out))


class CrossBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.self_e = AttnResidual(d_model, n_heads, dropout)
        self.self_a = AttnResidual(d_model, n_heads, dropout)
        self.cross_e = AttnResidual(d_model, n_heads, dropout)
        self.cross_a = AttnResidual(d_model, n_heads, dropout)
        self.ffn_e = FFN(d_model, dropout)
        self.ffn_a = FFN(d_model, dropout)

    def forward(self, e_tok, a_tok, cond_tok):
        e_tok = self.self_e(e_tok, e_tok, e_tok)
        a_tok = self.self_a(a_tok, a_tok, a_tok)
        a_ctx = torch.cat([a_tok, cond_tok], dim=1)
        e_ctx = torch.cat([e_tok, cond_tok], dim=1)
        e_tok = self.cross_e(e_tok, a_ctx, a_ctx)
        a_tok = self.cross_a(a_tok, e_ctx, e_ctx)
        e_tok = self.ffn_e(e_tok)
        a_tok = self.ffn_a(a_tok)
        return e_tok, a_tok


class LowRankHead(nn.Module):
    def __init__(self, in_dim, out_dim, rank):
        super().__init__()
        self.proj = nn.Linear(in_dim, rank)
        self.weight = nn.Parameter(torch.randn(rank, out_dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, h):
        z = self.proj(h)
        return z @ self.weight + self.bias


class BiCrossAttentionNetAblation(nn.Module):
    def __init__(
        self,
        n_expr: int,
        n_site: int,
        n_cond: int,
        hidden_vec: int = HIDDEN_VEC,
        d_model: int = D_MODEL,
        e_tokens: int = E_TOKENS,
        a_tokens: int = A_TOKENS,
        n_heads: int = N_HEADS,
        n_blocks: int = N_XATTN_BLOCKS,
        dropout: float = DROPOUT,
        cond_emb_dim: int = COND_EMB_DIM,
        decode_rank: int = DECODE_RANK,
        use_cond: bool = True,
    ):
        super().__init__()
        self.use_cond = use_cond
        self.cond_emb_dim = cond_emb_dim if use_cond else 1
        self.cond_emb = nn.Embedding(max(1, n_cond), self.cond_emb_dim)
        self.cond_to_token = nn.Linear(self.cond_emb_dim, d_model)

        self.enc_e = VecEncoder(n_expr, hidden_vec, dropout)
        self.enc_a = VecEncoder(n_site, hidden_vec, dropout)

        self.e_tok_proj = TokenProjector(hidden_vec, e_tokens, d_model, dropout)
        self.a_tok_proj = TokenProjector(hidden_vec, a_tokens, d_model, dropout)

        self.blocks = nn.ModuleList([CrossBlock(d_model, n_heads, dropout) for _ in range(n_blocks)])

        self.fuse = nn.Sequential(
            nn.Linear(hidden_vec * 2 + d_model * 2 + self.cond_emb_dim, hidden_vec),
            nn.GELU(),
            nn.LayerNorm(hidden_vec),
            nn.Dropout(dropout),
            nn.Linear(hidden_vec, hidden_vec),
            nn.GELU(),
            nn.LayerNorm(hidden_vec),
            nn.Dropout(dropout),
        )

        self.head_e = LowRankHead(hidden_vec, n_expr, decode_rank)
        self.head_a_logit = LowRankHead(hidden_vec, n_site, decode_rank)
        self.head_a_calib = LowRankHead(hidden_vec, n_site, max(64, decode_rank // 2))

    def forward(self, xe, xa, mE, mA, cond_id):
        if self.use_cond:
            c = self.cond_emb(cond_id)
        else:
            c = torch.zeros((xe.shape[0], self.cond_emb_dim), dtype=xe.dtype, device=xe.device)
        cond_tok = self.cond_to_token(c).unsqueeze(1)

        hE = self.enc_e(xe, mE)
        hA = self.enc_a(xa, mA)

        e_tok = self.e_tok_proj(hE)
        a_tok = self.a_tok_proj(hA)

        for blk in self.blocks:
            e_tok, a_tok = blk(e_tok, a_tok, cond_tok)

        e_pool = e_tok.mean(dim=1)
        a_pool = a_tok.mean(dim=1)

        fused = self.fuse(torch.cat([hE, hA, e_pool, a_pool, c], dim=1))

        pred_e = self.head_e(fused)
        pred_a_logit = self.head_a_logit(fused)
        pred_a_ratio = torch.sigmoid(pred_a_logit + self.head_a_calib(fused))
        return pred_e, pred_a_logit, pred_a_ratio


# =========================================================
# training / eval utilities
# =========================================================
def mask_continuous(x, rate):
    if rate <= 0:
        return x, torch.zeros_like(x)
    if rate >= 1.0:
        m = torch.ones_like(x)
        return torch.zeros_like(x), m
    m = (torch.rand_like(x) < rate).float()
    return x * (1.0 - m), m


def mask_with_valid(x, valid, rate):
    if rate <= 0:
        return x, torch.zeros_like(x)
    if rate >= 1.0:
        m = valid.clone().float()
        return torch.zeros_like(x), m
    m = ((torch.rand_like(x) < rate).float() * valid.float())
    return x * (1.0 - m), m


def weighted_mse(pred, target, weight, valid):
    w = weight * valid
    return ((pred - target) ** 2 * w).sum() / (w.sum() + 1e-8)


def weighted_mae(pred, target, weight, valid):
    w = weight * valid
    return (torch.abs(pred - target) * w).sum() / (w.sum() + 1e-8)


def weighted_binom_nll(pred_ratio, a_count, b_count, weight, valid, eps=1e-6):
    p = torch.clamp(pred_ratio, eps, 1.0 - eps)
    cov = a_count + b_count
    nll = -(b_count * torch.log(p) + a_count * torch.log(1.0 - p)) / torch.clamp(cov, min=1.0)
    w = weight * valid
    return (nll * w).sum() / (w.sum() + 1e-8)


def build_inputs_for_mode(xe, xa, a_valid, mode, mask_e, mask_a):
    if mode in {"balanced", "joint"}:
        xe_in, mE = mask_continuous(xe, mask_e)
        xa_in, mA = mask_with_valid(xa, a_valid, mask_a)
        loss_mask_e = mE
        loss_mask_a = mA
    elif mode == "a_from_e":
        xe_in, mE = mask_continuous(xe, mask_e)
        xa_in = torch.zeros_like(xa)
        mA = a_valid.float()
        loss_mask_e = mE
        loss_mask_a = a_valid.float()
    elif mode == "e_from_a":
        xe_in = torch.zeros_like(xe)
        xa_in, mA = mask_with_valid(xa, a_valid, mask_a)
        mE = torch.ones_like(xe)
        loss_mask_e = torch.ones_like(xe)
        loss_mask_a = mA
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return xe_in, xa_in, mE, mA, loss_mask_e, loss_mask_a


def compute_losses(model, batch, cfg, device, variant_cfg):
    xe, xa, ye, ya_logit, ya_ratio, ya_cov, ya_A, ya_B, a_valid_tr, a_valid_ev, wA, cid = batch
    xe = xe.to(device)
    xa = xa.to(device)
    ye = ye.to(device)
    ya_logit = ya_logit.to(device)
    ya_ratio = ya_ratio.to(device)
    ya_cov = ya_cov.to(device)
    ya_A = ya_A.to(device)
    ya_B = ya_B.to(device)
    a_valid_tr = a_valid_tr.to(device)
    cid = cid.to(device)

    if variant_cfg["collapse_cond"]:
        cid = torch.zeros_like(cid)

    if variant_cfg["remove_rare_weight"]:
        wA_use = torch.log1p(ya_cov).float()
    else:
        wA_use = wA.to(device)

    xe_in, xa_in, mE, mA, loss_mask_e, loss_mask_a = build_inputs_for_mode(
        xe, xa, a_valid_tr, cfg["mode"], cfg["mask_e"], cfg["mask_a"]
    )

    pred_e, pred_a_logit, pred_a_ratio = model(xe_in, xa_in, mE, mA, cid)

    loss_e = weighted_mse(pred_e, ye, torch.ones_like(ye), loss_mask_e)
    loss_a_logit = weighted_mse(pred_a_logit, ya_logit, wA_use, loss_mask_a)
    loss_a_ratio = weighted_mse(pred_a_ratio, ya_ratio, wA_use, loss_mask_a)
    loss_a_calib = weighted_mae(torch.sigmoid(pred_a_logit), ya_ratio, wA_use, loss_mask_a)
    loss_a_binom = weighted_binom_nll(pred_a_ratio, ya_A, ya_B, wA_use, loss_mask_a)

    w_a_calib = 0.0 if variant_cfg["remove_aux_edit_loss"] else cfg["w_a_calib"]
    w_a_binom = 0.0 if variant_cfg["remove_aux_edit_loss"] else cfg["w_a_binom"]

    loss = (
        cfg["w_e"] * loss_e +
        cfg["w_a_logit"] * loss_a_logit +
        cfg["w_a_ratio"] * loss_a_ratio +
        w_a_calib * loss_a_calib +
        w_a_binom * loss_a_binom
    )

    detail = {
        "loss": float(loss.item()),
        "loss_e": float(loss_e.item()),
        "loss_a_logit": float(loss_a_logit.item()),
        "loss_a_ratio": float(loss_a_ratio.item()),
        "loss_a_calib": float(loss_a_calib.item()),
        "loss_a_binom": float(loss_a_binom.item()),
    }
    return loss, detail


@torch.no_grad()
def evaluate_direction(model, loader, device, mode, meta_df=None, collapse_cond=False):
    model.eval()
    all_e_t, all_e_p, all_e_v = [], [], []
    all_a_t, all_a_p, all_a_v = [], [], []
    sample_e_corr, sample_a_corr = [], []
    sample_e_rmse, sample_a_rmse = [], []
    source_stats = {}
    row_offset = 0

    for batch in loader:
        xe, xa, ye, ya_logit, ya_ratio, ya_cov, ya_A, ya_B, a_valid_tr, a_valid_ev, wA, cid = batch
        xe = xe.to(device)
        xa = xa.to(device)
        ye = ye.to(device)
        ya_ratio = ya_ratio.to(device)
        a_valid_ev = a_valid_ev.to(device)
        cid = cid.to(device)
        if collapse_cond:
            cid = torch.zeros_like(cid)

        xe_in, xa_in, mE, mA, e_eval, a_eval = build_evaluation_inputs(
            xe, xa, a_valid_ev, mode, row_offset=row_offset
        )

        pred_e, pred_a_logit, pred_a_ratio = model(xe_in, xa_in, mE, mA, cid)

        et = ye.cpu().numpy()
        ep = pred_e.cpu().numpy()
        at = ya_ratio.cpu().numpy()
        ap = pred_a_ratio.cpu().numpy()
        ev = e_eval.cpu().numpy()
        av = a_eval.cpu().numpy()

        all_e_t.append(et)
        all_e_p.append(ep)
        all_e_v.append(ev)
        all_a_t.append(at)
        all_a_p.append(ap)
        all_a_v.append(av)

        for i in range(et.shape[0]):
            e_mask = ev[i] > 0
            if e_mask.sum() >= 3:
                sample_e_corr.append(corr_safe(et[i, e_mask], ep[i, e_mask]))
                sample_e_rmse.append(float(np.sqrt(np.mean((et[i, e_mask] - ep[i, e_mask]) ** 2))))
            a_mask = av[i] > 0
            if a_mask.sum() >= 3:
                sample_a_corr.append(corr_safe(at[i, a_mask], ap[i, a_mask]))
                sample_a_rmse.append(float(np.sqrt(np.mean((at[i, a_mask] - ap[i, a_mask]) ** 2))))

        if meta_df is not None:
            batch_rows = meta_df.iloc[row_offset:row_offset + et.shape[0]]
            for i, src in enumerate(batch_rows["source"].astype(str).tolist()):
                source_stats.setdefault(
                    src, {"e_t": [], "e_p": [], "e_v": [], "a_t": [], "a_p": [], "a_v": []}
                )
                source_stats[src]["e_t"].append(et[i])
                source_stats[src]["e_p"].append(ep[i])
                source_stats[src]["e_v"].append(ev[i])
                source_stats[src]["a_t"].append(at[i])
                source_stats[src]["a_p"].append(ap[i])
                source_stats[src]["a_v"].append(av[i])
        row_offset += et.shape[0]

    Et = np.concatenate(all_e_t, axis=0)
    Ep = np.concatenate(all_e_p, axis=0)
    Ev = np.concatenate(all_e_v, axis=0)
    At = np.concatenate(all_a_t, axis=0)
    Ap = np.concatenate(all_a_p, axis=0)
    Av = np.concatenate(all_a_v, axis=0)

    flat_e_t = Et[Ev > 0]
    flat_e_p = Ep[Ev > 0]
    flat_a_t = At[Av > 0]
    flat_a_p = Ap[Av > 0]

    a_site_corrs = []
    for j in range(At.shape[1]):
        mask = Av[:, j] > 0
        if mask.sum() >= 3:
            a_site_corrs.append(corr_safe(At[mask, j], Ap[mask, j]))
    a_site_corrs = [x for x in a_site_corrs if np.isfinite(x)]
    sample_e_corr = [x for x in sample_e_corr if np.isfinite(x)]
    sample_a_corr = [x for x in sample_a_corr if np.isfinite(x)]
    sample_e_rmse = [x for x in sample_e_rmse if np.isfinite(x)]
    sample_a_rmse = [x for x in sample_a_rmse if np.isfinite(x)]

    out = {
        "E": {
            "global_pearson": corr_safe(flat_e_t, flat_e_p),
            "global_spearman": safe_spearman(flat_e_t, flat_e_p),
            "global_mae": float(np.mean(np.abs(flat_e_t - flat_e_p))),
            "global_rmse": float(np.sqrt(np.mean((flat_e_t - flat_e_p) ** 2))),
            "sample_pearson_median": float(np.median(sample_e_corr)) if sample_e_corr else np.nan,
            "sample_rmse_median": float(np.median(sample_e_rmse)) if sample_e_rmse else np.nan,
            "n_eval_points": int((Ev > 0).sum()),
        },
        "A_ratio": {
            "global_pearson": corr_safe(flat_a_t, flat_a_p),
            "global_spearman": safe_spearman(flat_a_t, flat_a_p),
            "global_mae": float(np.mean(np.abs(flat_a_t - flat_a_p))) if len(flat_a_t) else np.nan,
            "global_rmse": float(np.sqrt(np.mean((flat_a_t - flat_a_p) ** 2))) if len(flat_a_t) else np.nan,
            "site_pearson_median": float(np.median(a_site_corrs)) if a_site_corrs else np.nan,
            "sample_pearson_median": float(np.median(sample_a_corr)) if sample_a_corr else np.nan,
            "sample_rmse_median": float(np.median(sample_a_rmse)) if sample_a_rmse else np.nan,
            "n_eval_points": int((Av > 0).sum()),
        }
    }

    if source_stats:
        by_source = {}
        for src, d in source_stats.items():
            e_t = np.stack(d["e_t"], axis=0)
            e_p = np.stack(d["e_p"], axis=0)
            e_v = np.stack(d["e_v"], axis=0)
            a_t = np.stack(d["a_t"], axis=0)
            a_p = np.stack(d["a_p"], axis=0)
            a_v = np.stack(d["a_v"], axis=0)
            by_source[src] = {
                "E_pearson": corr_safe(e_t[e_v > 0], e_p[e_v > 0]),
                "E_rmse": float(np.sqrt(np.mean((e_t[e_v > 0] - e_p[e_v > 0]) ** 2))),
                "E_n": int((e_v > 0).sum()),
                "A_pearson": corr_safe(a_t[a_v > 0], a_p[a_v > 0]),
                "A_rmse": float(np.sqrt(np.mean((a_t[a_v > 0] - a_p[a_v > 0]) ** 2))) if (a_v > 0).sum() else np.nan,
                "A_n": int((a_v > 0).sum()),
            }
        out["by_source"] = by_source
    return out


def phase_score(res, key):
    if key == "balanced":
        return (
            0.20 * res["recon"]["E"]["global_pearson"] +
            0.30 * res["recon"]["A_ratio"]["global_pearson"] +
            0.50 * res["a_from_e"]["A_ratio"]["global_pearson"]
        )
    if key == "a_from_e":
        return res["a_from_e"]["A_ratio"]["global_pearson"]
    if key == "e_from_a":
        return res["e_from_a"]["E"]["global_pearson"]
    if key == "joint":
        return (
            0.15 * res["recon"]["E"]["global_pearson"] +
            0.25 * res["recon"]["A_ratio"]["global_pearson"] +
            0.50 * res["a_from_e"]["A_ratio"]["global_pearson"] +
            0.10 * res["e_from_a"]["E"]["global_pearson"]
        )
    raise ValueError(key)


def summarize_phase_eval(res):
    return (
        f"recon(E={res['recon']['E']['global_pearson']:.4f}, A={res['recon']['A_ratio']['global_pearson']:.4f}) | "
        f"A_from_E(A={res['a_from_e']['A_ratio']['global_pearson']:.4f}) | "
        f"E_from_A(E={res['e_from_a']['E']['global_pearson']:.4f})"
    )


def final_selection_score(val_payload: Dict, criterion: str = "a_from_e_primary") -> float:
    if criterion == "a_from_e_primary":
        return float(val_payload.get("a_from_e", {}).get("A_ratio", {}).get("global_pearson", np.nan))
    if criterion == "joint":
        return float(
            0.15 * val_payload.get("recon", {}).get("E", {}).get("global_pearson", np.nan) +
            0.25 * val_payload.get("recon", {}).get("A_ratio", {}).get("global_pearson", np.nan) +
            0.50 * val_payload.get("a_from_e", {}).get("A_ratio", {}).get("global_pearson", np.nan) +
            0.10 * val_payload.get("e_from_a", {}).get("E", {}).get("global_pearson", np.nan)
        )
    raise ValueError(f"Unknown final selection criterion: {criterion}")


def select_final_phase(metric_dir: str, phase_names: List[str], criterion: str = "a_from_e_primary"):
    rows = []
    for phase_idx, phase_name in enumerate(phase_names):
        fp = os.path.join(metric_dir, f"{phase_name}_val_best.json")
        if not os.path.exists(fp):
            continue
        with open(fp, "r") as f:
            payload = json.load(f)

        rows.append({
            "phase": phase_name,
            "phase_order": phase_idx,
            "selection_score": final_selection_score(payload, criterion),
            "recon_E_pearson": payload.get("recon", {}).get("E", {}).get("global_pearson", np.nan),
            "recon_A_pearson": payload.get("recon", {}).get("A_ratio", {}).get("global_pearson", np.nan),
            "a_from_e_A_pearson": payload.get("a_from_e", {}).get("A_ratio", {}).get("global_pearson", np.nan),
            "e_from_a_E_pearson": payload.get("e_from_a", {}).get("E", {}).get("global_pearson", np.nan),
        })

    if len(rows) == 0:
        return phase_names[-1], pd.DataFrame()

    df = pd.DataFrame(rows)
    finite = pd.to_numeric(df["selection_score"], errors="coerce")
    if finite.notna().any():
        best_idx = int(np.nanargmax(finite.values))
        best_phase = str(df.iloc[best_idx]["phase"])
    else:
        best_phase = phase_names[-1]
    return best_phase, df


@torch.no_grad()
def predict_mode(model, loader, device, mode, collapse_cond=False):
    model.eval()
    all_ye_true, all_ye_pred = [], []
    all_ya_ratio_true, all_ya_ratio_pred = [], []
    all_ya_logit_true, all_ya_logit_pred = [], []
    all_a_valid_eval, all_e_eval_mask, all_a_eval_mask, all_cond_id = [], [], [], []
    all_xe, all_xa = [], []

    row_offset = 0
    for batch in loader:
        xe, xa, ye, ya_logit, ya_ratio, ya_cov, ya_A, ya_B, a_valid_tr, a_valid_ev, wA, cid = batch
        xe = xe.to(device)
        xa = xa.to(device)
        ye = ye.to(device)
        ya_logit = ya_logit.to(device)
        ya_ratio = ya_ratio.to(device)
        a_valid_ev = a_valid_ev.to(device)
        cid = cid.to(device)
        if collapse_cond:
            cid = torch.zeros_like(cid)

        xe_in, xa_in, mE, mA, e_eval, a_eval = build_evaluation_inputs(
            xe, xa, a_valid_ev, mode, row_offset=row_offset
        )

        pred_e, pred_a_logit, pred_a_ratio = model(xe_in, xa_in, mE, mA, cid)

        all_ye_true.append(ye.cpu().numpy().astype(np.float32))
        all_ye_pred.append(pred_e.cpu().numpy().astype(np.float32))
        all_ya_ratio_true.append(ya_ratio.cpu().numpy().astype(np.float32))
        all_ya_ratio_pred.append(pred_a_ratio.cpu().numpy().astype(np.float32))
        all_ya_logit_true.append(ya_logit.cpu().numpy().astype(np.float32))
        all_ya_logit_pred.append(pred_a_logit.cpu().numpy().astype(np.float32))
        all_a_valid_eval.append(a_valid_ev.cpu().numpy().astype(np.float32))
        all_e_eval_mask.append(e_eval.cpu().numpy().astype(np.float32))
        all_a_eval_mask.append(a_eval.cpu().numpy().astype(np.float32))
        all_cond_id.append(cid.cpu().numpy().astype(np.int64))
        all_xe.append(xe.cpu().numpy().astype(np.float32))
        all_xa.append(xa.cpu().numpy().astype(np.float32))
        row_offset += xe.shape[0]

    return {
        "ye_true": np.concatenate(all_ye_true, axis=0),
        "ye_pred": np.concatenate(all_ye_pred, axis=0),
        "ya_ratio_true": np.concatenate(all_ya_ratio_true, axis=0),
        "ya_ratio_pred": np.concatenate(all_ya_ratio_pred, axis=0),
        "ya_logit_true": np.concatenate(all_ya_logit_true, axis=0),
        "ya_logit_pred": np.concatenate(all_ya_logit_pred, axis=0),
        "a_valid_eval": np.concatenate(all_a_valid_eval, axis=0),
        "e_eval_mask": np.concatenate(all_e_eval_mask, axis=0),
        "a_eval_mask": np.concatenate(all_a_eval_mask, axis=0),
        "cond_id": np.concatenate(all_cond_id, axis=0),
        "xe_input": np.concatenate(all_xe, axis=0),
        "xa_input": np.concatenate(all_xa, axis=0),
    }


def run_phase(model, dl_tr, dl_va, device, cfg, meta_va, variant_cfg, model_dir, metric_dir):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(cfg["epochs"]), 1))
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP and torch.cuda.is_available())

    best_score = None
    best_epoch = 0
    bad = 0

    phase_ckpt = os.path.join(model_dir, f"{cfg['name']}_best.pt")
    phase_val_json = os.path.join(metric_dir, f"{cfg['name']}_val_best.json")
    phase_hist_rows = []

    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        buf = []

        for step, batch in enumerate(dl_tr, start=1):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=USE_AMP and torch.cuda.is_available()):
                loss, det = compute_losses(model, batch, cfg, device, variant_cfg)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt)
            scaler.update()

            buf.append(det)
            phase_hist_rows.append({
                "phase": cfg["name"],
                "epoch": ep,
                "step": step,
                **det,
            })

            if step % LOG_EVERY == 0:
                mean_loss = np.mean([x["loss"] for x in buf[-LOG_EVERY:]])
                mean_le = np.mean([x["loss_e"] for x in buf[-LOG_EVERY:]])
                mean_lal = np.mean([x["loss_a_logit"] for x in buf[-LOG_EVERY:]])
                mean_lab = np.mean([x["loss_a_binom"] for x in buf[-LOG_EVERY:]])
                print(
                    f"[{variant_cfg['variant']}::{cfg['name']}] ep={ep:03d} step={step:04d} "
                    f"loss={mean_loss:.5f} e={mean_le:.5f} a_logit={mean_lal:.5f} a_binom={mean_lab:.5f}"
                )

        scheduler.step()

        val_res = {
            "recon": evaluate_direction(model, dl_va, device, "recon", meta_va, collapse_cond=variant_cfg["collapse_cond"]),
            "a_from_e": evaluate_direction(model, dl_va, device, "a_from_e", meta_va, collapse_cond=variant_cfg["collapse_cond"]),
            "e_from_a": evaluate_direction(model, dl_va, device, "e_from_a", meta_va, collapse_cond=variant_cfg["collapse_cond"]),
        }
        score = phase_score(val_res, cfg["score"])
        print(f"[{variant_cfg['variant']}::{cfg['name']}] ep={ep:03d} score={score:.4f} | {summarize_phase_eval(val_res)}")

        if best_score is None or (np.isfinite(score) and score > best_score):
            best_score = score
            best_epoch = ep
            bad = 0
            torch.save(model.state_dict(), phase_ckpt)
            payload = dict(val_res)
            payload["_best_epoch"] = int(best_epoch)
            payload["_best_score"] = float(best_score)
            with open(phase_val_json, "w") as f:
                json.dump(payload, f, indent=2)
        else:
            bad += 1
            if bad >= EARLY_STOP_PATIENCE:
                print(f"[{variant_cfg['variant']}::{cfg['name']}] early stop after {EARLY_STOP_PATIENCE} bad epochs")
                break

    print(f"[{variant_cfg['variant']}::{cfg['name']}] best_epoch={best_epoch} best_score={best_score:.4f}")
    model.load_state_dict(torch_load_state(phase_ckpt, device))
    hist_df = pd.DataFrame(phase_hist_rows)
    hist_df.to_csv(os.path.join(metric_dir, f"{cfg['name']}_train_history.tsv"), sep="\t", index=False)
    return model, {"phase": cfg["name"], "best_epoch": int(best_epoch), "best_score": float(best_score)}


# =========================================================
# variant configuration
# =========================================================
def make_variant_cfg(name: str) -> Dict:
    cfg = {
        "variant": name,
        "collapse_cond": False,
        "remove_rare_weight": False,
        "remove_aux_edit_loss": False,
        "n_blocks": N_XATTN_BLOCKS,
        "phases": copy.deepcopy(PHASES),
        "use_cond": True,
        "final_select_metric": "a_from_e_primary",
    }
    if name == "full":
        pass
    elif name == "no_cond":
        cfg["collapse_cond"] = True
        cfg["use_cond"] = False
    elif name == "no_rare_weight":
        cfg["remove_rare_weight"] = True
    elif name == "no_aux_edit_loss":
        cfg["remove_aux_edit_loss"] = True
    elif name == "phase13_only":
        cfg["phases"] = [copy.deepcopy(x) for x in PHASES if x["name"] in {"phase1_balanced", "phase3_A_from_E"}]
    elif name == "phase3_only":
        cfg["phases"] = [copy.deepcopy(x) for x in PHASES if x["name"] == "phase3_A_from_E"]
    elif name == "shallow_xattn":
        cfg["n_blocks"] = 1
    else:
        raise ValueError(f"Unknown variant: {name}")

    cfg["final_ckpt_phase"] = cfg["phases"][-1]["name"]
    cfg["selected_final_ckpt_phase"] = cfg["final_ckpt_phase"]
    return cfg


# =========================================================
# main
# =========================================================
def main():
    ap = argparse.ArgumentParser(description="Train benchmark/ablation variants for bi_xattn_v4")
    ap.add_argument(
        "--variants",
        type=str,
        default="no_cond,no_rare_weight,no_aux_edit_loss,phase13_only,phase3_only,shallow_xattn",
        help="comma-separated variants; include 'full' if you want to retrain full model",
    )
    ap.add_argument("--out_root", type=str, default=os.path.join(RUN_DIR, "ablation_suite"))
    ap.add_argument("--force", action="store_true", help="overwrite existing variant outputs")
    args = ap.parse_args()

    set_seed(SPLIT_SEED)
    ensure_dir(args.out_root)

    _, dl_tr, dl_va, dl_te = make_loaders()
    meta = pd.read_csv(os.path.join(SPLIT_DIR, "sample_meta.tsv"), sep="\t")
    idx_va = np.load(os.path.join(SPLIT_DIR, "idx_val.npy"))
    idx_te = np.load(os.path.join(SPLIT_DIR, "idx_test.npy"))
    meta_va = meta.iloc[idx_va].reset_index(drop=True)
    meta_te = meta.iloc[idx_te].reset_index(drop=True)

    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    with open(os.path.join(CACHE_DIR, "cache_info.json"), "r") as f:
        ci = json.load(f)

    variants = [x.strip() for x in str(args.variants).split(",") if x.strip()]
    all_rows = []

    for variant_name in variants:
        vcfg = make_variant_cfg(variant_name)
        out_dir = os.path.join(args.out_root, variant_name)
        model_dir = os.path.join(out_dir, "model")
        metric_dir = os.path.join(out_dir, "metrics")
        export_dir = os.path.join(out_dir, "export")
        for d in [out_dir, model_dir, metric_dir, export_dir]:
            ensure_dir(d)

        test_json = os.path.join(metric_dir, "test_metrics_final.json")
        if os.path.exists(test_json) and not args.force:
            print(f"[SKIP] {variant_name}: found existing {test_json}")
            continue

        with open(os.path.join(out_dir, "ablation_config.json"), "w") as f:
            json.dump(vcfg, f, indent=2)

        n_cond_model = 1 if vcfg["collapse_cond"] else int(ci["n_cond"])
        model = BiCrossAttentionNetAblation(
            ci["n_expr"], ci["n_site"], n_cond_model,
            n_blocks=vcfg["n_blocks"],
            use_cond=vcfg["use_cond"],
        ).to(device)

        phase_rows = []
        for ph in vcfg["phases"]:
            model, row = run_phase(model, dl_tr, dl_va, device, ph, meta_va, vcfg, model_dir, metric_dir)
            phase_rows.append(row)
        pd.DataFrame(phase_rows).to_csv(os.path.join(metric_dir, "phase_best_summary.tsv"), sep="\t", index=False)

        phase_names = [ph["name"] for ph in vcfg["phases"]]
        selected_phase, selection_df = select_final_phase(
            metric_dir=metric_dir,
            phase_names=phase_names,
            criterion=vcfg["final_select_metric"],
        )
        vcfg["selected_final_ckpt_phase"] = selected_phase
        with open(os.path.join(out_dir, "ablation_config.json"), "w") as f:
            json.dump(vcfg, f, indent=2)

        if len(selection_df) > 0:
            selection_df.to_csv(os.path.join(metric_dir, "final_phase_selection.tsv"), sep="\t", index=False)
        print(f"[{variant_name}] selected final checkpoint phase = {selected_phase}")

        final_ckpt = os.path.join(model_dir, f"{selected_phase}_best.pt")
        if not os.path.exists(final_ckpt):
            raise FileNotFoundError(f"final checkpoint not found for {variant_name}: {final_ckpt}")
        model.load_state_dict(torch_load_state(final_ckpt, device))

        final_res = {
            "recon": evaluate_direction(model, dl_te, device, "recon", meta_te, collapse_cond=vcfg["collapse_cond"]),
            "a_from_e": evaluate_direction(model, dl_te, device, "a_from_e", meta_te, collapse_cond=vcfg["collapse_cond"]),
            "e_from_a": evaluate_direction(model, dl_te, device, "e_from_a", meta_te, collapse_cond=vcfg["collapse_cond"]),
            "final_ckpt_phase": selected_phase,
            "variant": variant_name,
            "final_select_metric": vcfg["final_select_metric"],
        }
        with open(test_json, "w") as f:
            json.dump(final_res, f, indent=2)
        print(json.dumps(final_res, indent=2))

        recon = predict_mode(model, dl_te, device, "recon", collapse_cond=vcfg["collapse_cond"])
        a_from_e = predict_mode(model, dl_te, device, "a_from_e", collapse_cond=vcfg["collapse_cond"])
        e_from_a = predict_mode(model, dl_te, device, "e_from_a", collapse_cond=vcfg["collapse_cond"])

        npz_fp = os.path.join(export_dir, "eval_cache_test.npz")
        np.savez_compressed(
            npz_fp,
            ye_true=recon["ye_true"],
            ye_pred_recon=recon["ye_pred"],
            ye_pred_a_from_e=a_from_e["ye_pred"],
            ye_pred_e_from_a=e_from_a["ye_pred"],
            ya_ratio_true=recon["ya_ratio_true"],
            ya_ratio_pred_recon=recon["ya_ratio_pred"],
            ya_ratio_pred_a_from_e=a_from_e["ya_ratio_pred"],
            ya_ratio_pred_e_from_a=e_from_a["ya_ratio_pred"],
            ya_logit_true=recon["ya_logit_true"],
            ya_logit_pred_recon=recon["ya_logit_pred"],
            ya_logit_pred_a_from_e=a_from_e["ya_logit_pred"],
            ya_logit_pred_e_from_a=e_from_a["ya_logit_pred"],
            a_valid_eval=recon["a_valid_eval"],
            e_recon_mask=recon["e_eval_mask"],
            a_recon_mask=recon["a_eval_mask"],
            cond_id=recon["cond_id"],
            xe_input_test=recon["xe_input"],
            xa_input_test=recon["xa_input"],
            recon_eval_seed=np.asarray(RECON_EVAL_SEED, dtype=np.int64),
            recon_mask_expression_rate=np.asarray(RECON_EVAL_MASK_E, dtype=np.float32),
            recon_mask_editing_rate=np.asarray(RECON_EVAL_MASK_A, dtype=np.float32),
        )
        meta_te.to_csv(os.path.join(export_dir, "eval_cache_test.sample_meta.tsv"), sep="\t", index=False)

        all_rows.append({
            "variant": variant_name,
            "recon_E": final_res["recon"]["E"]["global_pearson"],
            "recon_A": final_res["recon"]["A_ratio"]["global_pearson"],
            "a_from_e_A": final_res["a_from_e"]["A_ratio"]["global_pearson"],
            "e_from_a_E": final_res["e_from_a"]["E"]["global_pearson"],
            "final_ckpt_phase": selected_phase,
        })

    if all_rows:
        pd.DataFrame(all_rows).to_csv(os.path.join(args.out_root, "ablation_summary.tsv"), sep="\t", index=False)
        print(f"[DONE] saved ablation summary: {os.path.join(args.out_root, 'ablation_summary.tsv')}")


if __name__ == "__main__":
    main()
