import os
import json
import numpy as np
from scipy.stats import spearmanr
from config_bi_xattn_v4 import *


def corr_safe(a, b):
    if len(a) < 3:
        return np.nan
    sa = np.std(a)
    sb = np.std(b)
    if sa < 1e-12 or sb < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def metric_vec(y_true, y_pred):
    pear = corr_safe(y_true, y_pred)
    spear = float(spearmanr(y_true, y_pred).correlation) if len(y_true) >= 3 else np.nan
    mae = float(np.mean(np.abs(y_true - y_pred))) if len(y_true) else np.nan
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if len(y_true) else np.nan
    return {"pearson": pear, "spearman": spear, "mae": mae, "rmse": rmse}


def main():
    with open(os.path.join(CACHE_DIR, "cache_info.json"), "r") as f:
        ci = json.load(f)
    n = int(ci["n"])
    nE = int(ci["n_expr"])
    nS = int(ci["n_site"])

    Xe = np.memmap(os.path.join(CACHE_DIR, "X_expr_z.dat"),
                   dtype=np.dtype(DTYPE), mode="r", shape=(n, nE))
    Ya = np.memmap(os.path.join(CACHE_DIR, "Y_a_ratio.dat"),
                   dtype=np.dtype(DTYPE), mode="r", shape=(n, nS))
    Aev = np.memmap(os.path.join(CACHE_DIR, "A_valid_eval.dat"),
                    dtype=np.dtype(DTYPE), mode="r", shape=(n, nS))
    Atr = np.memmap(os.path.join(CACHE_DIR, "A_valid_train.dat"),
                    dtype=np.dtype(DTYPE), mode="r", shape=(n, nS))
    cond = np.load(os.path.join(CACHE_DIR, "cond_id.npy"))

    tr = np.load(os.path.join(SPLIT_DIR, "idx_train.npy"))
    va = np.load(os.path.join(SPLIT_DIR, "idx_val.npy"))
    te = np.load(os.path.join(SPLIT_DIR, "idx_test.npy"))

    expr_mean = np.asarray(Xe[tr], dtype=np.float32).mean(axis=0)
    ytr = np.asarray(Ya[tr], dtype=np.float32)
    vtr = np.asarray(Atr[tr], dtype=np.float32)
    a_mean = np.where(
        vtr.sum(axis=0) > 0,
        (ytr * vtr).sum(axis=0) / np.maximum(vtr.sum(axis=0), 1),
        0.0,
    )

    expr_cond_mean = {}
    a_cond_mean = {}
    for cid in np.unique(cond[tr]):
        idx = tr[cond[tr] == cid]
        expr_cond_mean[int(cid)] = np.asarray(Xe[idx], dtype=np.float32).mean(axis=0)

        yy = np.asarray(Ya[idx], dtype=np.float32)
        vv = np.asarray(Atr[idx], dtype=np.float32)
        aa = np.where(
            vv.sum(axis=0) > 0,
            (yy * vv).sum(axis=0) / np.maximum(vv.sum(axis=0), 1),
            a_mean,
        )
        a_cond_mean[int(cid)] = aa.astype(np.float32)

    out = {}
    for split_name, idx in [("val", va), ("test", te)]:
        ye = np.asarray(Xe[idx], dtype=np.float32)
        pe0 = np.broadcast_to(expr_mean, ye.shape)
        pe1 = np.stack([expr_cond_mean.get(int(cond[i]), expr_mean) for i in idx], axis=0)

        out[f"{split_name}_E_mean"] = metric_vec(ye.ravel(), pe0.ravel())
        out[f"{split_name}_E_cond_mean"] = metric_vec(ye.ravel(), pe1.ravel())

        ya = np.asarray(Ya[idx], dtype=np.float32)
        vv = np.asarray(Aev[idx], dtype=np.float32)
        pa0 = np.broadcast_to(a_mean, ya.shape)
        pa1 = np.stack([a_cond_mean.get(int(cond[i]), a_mean) for i in idx], axis=0)

        out[f"{split_name}_A_mean"] = metric_vec(ya[vv > 0], pa0[vv > 0])
        out[f"{split_name}_A_cond_mean"] = metric_vec(ya[vv > 0], pa1[vv > 0])

    with open(os.path.join(METRIC_DIR, "baseline_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
