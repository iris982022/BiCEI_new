from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from config_bi_xattn_v4 import *
from data_bi_v4 import make_loaders
from evaluation_masks_bi_v4 import build_evaluation_inputs
from model_bi_xattn_v4 import BiCrossAttentionNet


def torch_load_state(path: str, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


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


def metric_vec(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() == 0:
        return {"pearson": np.nan, "spearman": np.nan, "mae": np.nan, "rmse": np.nan}
    yt = y_true[m]
    yp = y_pred[m]
    return {
        "pearson": corr_safe(yt, yp),
        "spearman": float(spearmanr(yt, yp).correlation) if len(yt) >= 3 else np.nan,
        "mae": float(np.mean(np.abs(yt - yp))),
        "rmse": float(np.sqrt(np.mean((yt - yp) ** 2))),
    }


@torch.no_grad()
def predict_mode(model, loader, device, mode):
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


def main():
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    with open(os.path.join(CACHE_DIR, "cache_info.json"), "r") as f:
        ci = json.load(f)

    _, _, _, dl_te = make_loaders()
    idx_te = np.load(os.path.join(SPLIT_DIR, "idx_test.npy"))
    meta = pd.read_csv(os.path.join(SPLIT_DIR, "sample_meta.tsv"), sep="\t")
    meta_te = meta.iloc[idx_te].reset_index(drop=True).copy()

    out_dir = os.path.join(RUN_DIR, "phase_exports")
    os.makedirs(out_dir, exist_ok=True)
    meta_fp = os.path.join(out_dir, "eval_cache_test.sample_meta.tsv")
    meta_te.to_csv(meta_fp, sep="\t", index=False)

    model = BiCrossAttentionNet(ci["n_expr"], ci["n_site"], ci["n_cond"]).to(device)

    ckpt_names = [p["name"] for p in PHASES]
    rows: List[Dict] = []
    for ckpt_name in ckpt_names:
        ckpt = os.path.join(MODEL_DIR, f"{ckpt_name}_best.pt")
        if not os.path.exists(ckpt):
            print(f"[WARN] checkpoint missing: {ckpt}")
            continue
        print(f"[INFO] exporting {ckpt_name}")
        model.load_state_dict(torch_load_state(ckpt, device))

        recon = predict_mode(model, dl_te, device, "recon")
        a_from_e = predict_mode(model, dl_te, device, "a_from_e")
        e_from_a = predict_mode(model, dl_te, device, "e_from_a")

        out_fp = os.path.join(out_dir, f"{ckpt_name}.eval_cache_test.npz")
        np.savez_compressed(
            out_fp,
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
            idx_test=idx_te.astype(np.int64),
            checkpoint_phase=np.asarray(ckpt_name),
            split_seed=np.asarray(SPLIT_SEED, dtype=np.int64),
            recon_eval_seed=np.asarray(RECON_EVAL_SEED, dtype=np.int64),
            recon_mask_expression_rate=np.asarray(RECON_EVAL_MASK_E, dtype=np.float32),
            recon_mask_editing_rate=np.asarray(RECON_EVAL_MASK_A, dtype=np.float32),
        )

        av_recon = recon["a_eval_mask"] > 0
        ev_recon = recon["e_eval_mask"] > 0
        av_crossmodal = a_from_e["a_eval_mask"] > 0
        rows.extend([
            {
                "checkpoint": ckpt_name,
                "mode": "Recon",
                "endpoint": "Editing",
                **metric_vec(recon["ya_ratio_true"][av_recon], recon["ya_ratio_pred"][av_recon]),
            },
            {
                "checkpoint": ckpt_name,
                "mode": "A from E",
                "endpoint": "Editing",
                **metric_vec(a_from_e["ya_ratio_true"][av_crossmodal], a_from_e["ya_ratio_pred"][av_crossmodal]),
            },
            {
                "checkpoint": ckpt_name,
                "mode": "Recon",
                "endpoint": "Expression",
                **metric_vec(recon["ye_true"][ev_recon], recon["ye_pred"][ev_recon]),
            },
            {
                "checkpoint": ckpt_name,
                "mode": "E from A",
                "endpoint": "Expression",
                **metric_vec(e_from_a["ye_true"].ravel(), e_from_a["ye_pred"].ravel()),
            },
        ])
        print(f"[DONE] saved {out_fp}")

    summary_fp = os.path.join(out_dir, "phase_export_summary.tsv")
    pd.DataFrame(rows).to_csv(summary_fp, sep="\t", index=False)
    print(f"[DONE] saved summary: {summary_fp}")
    print(f"[DONE] saved meta: {meta_fp}")


if __name__ == "__main__":
    main()
