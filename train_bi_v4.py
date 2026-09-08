
import os
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from config_bi_xattn_v4 import *
from data_bi_v4 import make_loaders
from evaluation_masks_bi_v4 import build_evaluation_inputs
from model_bi_xattn_v4 import BiCrossAttentionNet


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def corr_safe(a, b):
    if len(a) < 3:
        return np.nan
    sa = np.std(a)
    sb = np.std(b)
    if sa < 1e-12 or sb < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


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
    """
    Count-aware term, stabilized by normalizing per site by coverage.
    Coverage still contributes through external weight = log1p(cov) * rare_site_weight.
    """
    p = torch.clamp(pred_ratio, eps, 1.0 - eps)
    cov = a_count + b_count
    # normalized per-count NLL to avoid domination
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


def compute_losses(model, batch, cfg, device):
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
    wA = wA.to(device)
    cid = cid.to(device)

    xe_in, xa_in, mE, mA, loss_mask_e, loss_mask_a = build_inputs_for_mode(
        xe, xa, a_valid_tr, cfg["mode"], cfg["mask_e"], cfg["mask_a"]
    )

    pred_e, pred_a_logit, pred_a_ratio = model(xe_in, xa_in, mE, mA, cid)

    loss_e = weighted_mse(pred_e, ye, torch.ones_like(ye), loss_mask_e)
    loss_a_logit = weighted_mse(pred_a_logit, ya_logit, wA, loss_mask_a)
    loss_a_ratio = weighted_mse(pred_a_ratio, ya_ratio, wA, loss_mask_a)
    loss_a_calib = weighted_mae(torch.sigmoid(pred_a_logit), ya_ratio, wA, loss_mask_a)
    loss_a_binom = weighted_binom_nll(pred_a_ratio, ya_A, ya_B, wA, loss_mask_a)

    loss = (
        cfg["w_e"] * loss_e +
        cfg["w_a_logit"] * loss_a_logit +
        cfg["w_a_ratio"] * loss_a_ratio +
        cfg["w_a_calib"] * loss_a_calib +
        cfg["w_a_binom"] * loss_a_binom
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
def evaluate_direction(model, loader, device, mode, meta_df=None):
    model.eval()
    all_e_t, all_e_p, all_e_v = [], [], []
    all_a_t, all_a_p, all_a_v = [], [], []
    sample_e_corr, sample_a_corr = [], []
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
            a_mask = av[i] > 0
            if a_mask.sum() >= 3:
                sample_a_corr.append(corr_safe(at[i, a_mask], ap[i, a_mask]))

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

    out = {
        "E": {
            "global_pearson": corr_safe(flat_e_t, flat_e_p),
            "global_spearman": float(spearmanr(flat_e_t, flat_e_p).correlation) if len(flat_e_t) >= 3 else np.nan,
            "global_mae": float(np.mean(np.abs(flat_e_t - flat_e_p))),
            "global_rmse": float(np.sqrt(np.mean((flat_e_t - flat_e_p) ** 2))),
            "sample_pearson_median": float(np.median(sample_e_corr)) if sample_e_corr else np.nan,
            "n_eval_points": int((Ev > 0).sum()),
        },
        "A_ratio": {
            "global_pearson": corr_safe(flat_a_t, flat_a_p),
            "global_spearman": float(spearmanr(flat_a_t, flat_a_p).correlation) if len(flat_a_t) >= 3 else np.nan,
            "global_mae": float(np.mean(np.abs(flat_a_t - flat_a_p))) if len(flat_a_t) else np.nan,
            "global_rmse": float(np.sqrt(np.mean((flat_a_t - flat_a_p) ** 2))) if len(flat_a_t) else np.nan,
            "site_pearson_median": float(np.median(a_site_corrs)) if a_site_corrs else np.nan,
            "sample_pearson_median": float(np.median(sample_a_corr)) if sample_a_corr else np.nan,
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
                "E_n": int((e_v > 0).sum()),
                "A_pearson": corr_safe(a_t[a_v > 0], a_p[a_v > 0]),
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


def run_phase(model, dl_tr, dl_va, device, cfg, meta_va):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(cfg["epochs"]), 1))
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP and torch.cuda.is_available())

    best_score = None
    best_epoch = 0
    bad = 0

    phase_ckpt = os.path.join(MODEL_DIR, f"{cfg['name']}_best.pt")
    phase_val_json = os.path.join(METRIC_DIR, f"{cfg['name']}_val_best.json")

    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        buf = []

        for step, batch in enumerate(dl_tr, start=1):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=USE_AMP and torch.cuda.is_available()):
                loss, det = compute_losses(model, batch, cfg, device)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt)
            scaler.update()

            buf.append(det)

            if step % LOG_EVERY == 0:
                mean_loss = np.mean([x["loss"] for x in buf[-LOG_EVERY:]])
                mean_le = np.mean([x["loss_e"] for x in buf[-LOG_EVERY:]])
                mean_lal = np.mean([x["loss_a_logit"] for x in buf[-LOG_EVERY:]])
                mean_lab = np.mean([x["loss_a_binom"] for x in buf[-LOG_EVERY:]])
                print(
                    f"[{cfg['name']}] ep={ep:03d} step={step:04d} "
                    f"loss={mean_loss:.5f} e={mean_le:.5f} a_logit={mean_lal:.5f} a_binom={mean_lab:.5f}"
                )

        scheduler.step()

        val_res = {
            "recon": evaluate_direction(model, dl_va, device, "recon", meta_va),
            "a_from_e": evaluate_direction(model, dl_va, device, "a_from_e", meta_va),
            "e_from_a": evaluate_direction(model, dl_va, device, "e_from_a", meta_va),
        }
        score = phase_score(val_res, cfg["score"])
        print(f"[{cfg['name']}] ep={ep:03d} score={score:.4f} | {summarize_phase_eval(val_res)}")

        if best_score is None or (np.isfinite(score) and score > best_score):
            best_score = score
            best_epoch = ep
            bad = 0
            torch.save(model.state_dict(), phase_ckpt)
            with open(phase_val_json, "w") as f:
                json.dump(val_res, f, indent=2)
        else:
            bad += 1
            if bad >= EARLY_STOP_PATIENCE:
                print(f"[{cfg['name']}] early stop after {EARLY_STOP_PATIENCE} bad epochs")
                break

    print(f"[{cfg['name']}] best_epoch={best_epoch} best_score={best_score:.4f}")
    model.load_state_dict(torch.load(phase_ckpt, map_location=device, weights_only=True))
    return model


def main():
    set_seed(SPLIT_SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(METRIC_DIR, exist_ok=True)

    ds_tr, dl_tr, dl_va, dl_te = make_loaders()
    meta = pd.read_csv(os.path.join(SPLIT_DIR, "sample_meta.tsv"), sep="\t")
    idx_va = np.load(os.path.join(SPLIT_DIR, "idx_val.npy"))
    idx_te = np.load(os.path.join(SPLIT_DIR, "idx_test.npy"))
    meta_va = meta.iloc[idx_va].reset_index(drop=True)
    meta_te = meta.iloc[idx_te].reset_index(drop=True)

    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    with open(os.path.join(CACHE_DIR, "cache_info.json"), "r") as f:
        ci = json.load(f)

    model = BiCrossAttentionNet(ci["n_expr"], ci["n_site"], ci["n_cond"]).to(device)

    for cfg in PHASES:
        model = run_phase(model, dl_tr, dl_va, device, cfg, meta_va)

    final_ckpt = os.path.join(MODEL_DIR, f"{FINAL_CKPT_PHASE}_best.pt")
    if not os.path.exists(final_ckpt):
        raise FileNotFoundError(f"[ERROR] final checkpoint not found: {final_ckpt}")

    model.load_state_dict(torch.load(final_ckpt, map_location=device, weights_only=True))

    final_res = {
        "recon": evaluate_direction(model, dl_te, device, "recon", meta_te),
        "a_from_e": evaluate_direction(model, dl_te, device, "a_from_e", meta_te),
        "e_from_a": evaluate_direction(model, dl_te, device, "e_from_a", meta_te),
        "final_ckpt_phase": FINAL_CKPT_PHASE,
    }

    with open(os.path.join(METRIC_DIR, "test_metrics_final.json"), "w") as f:
        json.dump(final_res, f, indent=2)

    print(json.dumps(final_res, indent=2))


if __name__ == "__main__":
    main()
