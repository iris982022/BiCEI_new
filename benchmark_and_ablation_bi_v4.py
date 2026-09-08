"""Legacy reconstruction/phase/ablation reporting suite.

The directional prediction benchmark entry point is benchmark_bi_v4.py.
This module retains the earlier PCR panel set and supplies the original
mean/ridge baseline definitions to the new directional runner.
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD

from evaluation_audit_bi_v4 import audit_shared_evaluation

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "figure.dpi": 180,
    "savefig.dpi": 300,
    "font.size": 10.8,
    "axes.titlesize": 14.0,
    "axes.labelsize": 12.8,
    "axes.linewidth": 1.1,
    "xtick.labelsize": 10.8,
    "ytick.labelsize": 10.8,
    "legend.fontsize": 10.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
})

# =========================================================
# unified SCI-style palette
# =========================================================

# ---- 4 mode colors for Fig00 / Fig05 ----
# user-requested order: first and fourth correspond to the two recon modes
C_EDIT_RECON = "#83B0BA"   # Editing Recon
C_AFROME     = "#AA9084"   # A from E
C_EXPR_RECON = "#8FB6D3"   # Expression Recon
C_EFROMA     = "#6A9C89"   # E from A

# ---- 5 benchmark model colors for Fig01 / Fig02 ----
# user-requested muted palette, FullModel fixed as red
C_FULL = "#A44A4A"         # FullModel
C_MEAN = "#5D5C61"         # GlobalMean
C_COND = "#8AA29E"         # CondMean
C_PCR  = "#D7B98E"         # PCR64
C_PCRC = "#D48E7E"         # PCR64+Cond

# darker companions
C_FULL_DARK = "#873C3C"
C_MEAN_DARK = "#4B4A4F"
C_COND_DARK = "#728A86"
C_PCR_DARK  = "#B99B72"
C_PCRC_DARK = "#B87463"

# source colors
C_GTEX = "#BFD2CE"
C_TCGA = "#DCC0BA"
C_GTEX_DARK = "#6F8884"
C_TCGA_DARK = "#9B6E65"

# stratified bars for Fig03 C/D/E/F
C_DARKBLUE  = "#DFDCD6"    # Fig03C
C_DARKROSE  = "#8A9174"    # Fig03D
C_DARKTEAL  = "#C9A898"    # Fig03E
C_DARKSAND  = "#C6925D"    # Fig03F
C_DARKSLATE = "#5D5C61"

# generic
C_GRID    = "#D9D9D9"
C_BLACK   = "#222222"
C_DEEPRED = "#8A2E2E"

# scatter colors
C_ORANGE_PT = "#B77A69"
C_BLUE_PT   = "#7C95A3"

MODEL_ORDER = ["GlobalMean", "CondMean", "PCR64", "PCR64+Cond", "FullModel"]
BENCH_LEGEND_ORDER = ["FullModel", "GlobalMean", "CondMean", "PCR64", "PCR64+Cond"]

MODEL_COLOR = {
    "GlobalMean": C_MEAN,
    "CondMean": C_COND,
    "PCR64": C_PCR,
    "PCR64+Cond": C_PCRC,
    "FullModel": C_FULL,
    "Recon": C_EDIT_RECON,
    "A from E": C_AFROME,
    "E from A": C_EFROMA,
}

# 7 colors for Fig06
VARIANT_COLOR = {
    "FullModel":       C_FULL,
    "no_cond":         C_COND,
    "no_rare_weight":  C_PCR,
    "no_aux_edit_loss": C_PCRC,
    "phase13_only":    "#B79B97",
    "phase3_only":     "#7A767A",
    "shallow_xattn":   "#9D8589",
}

METRIC_DISPLAY = {
    "pearson": "Pearson",
    "spearman": "Spearman",
    "mae": "MAE",
    "rmse": "RMSE",
    "r2": "R2",
}
PHASE_ORDER = ["phase1_balanced", "phase2_E_from_A", "phase3_A_from_E", "phase4_joint_Alight"]
PHASE_LABELS = ["Phase 1", "Phase 2", "Phase 3", "Phase 4"]


# =========================================================
# generic helpers
# =========================================================
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def savefig_both(fig: plt.Figure, prefix: str) -> None:
    fig.savefig(prefix + ".pdf", bbox_inches="tight")
    fig.savefig(prefix + ".png", bbox_inches="tight")
    plt.close(fig)


def beautify(ax, grid_y=True, grid_x=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_y:
        ax.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.8, alpha=0.82)
    if grid_x:
        ax.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.8, alpha=0.82)
    ax.set_axisbelow(True)


def add_panel_letter(ax, letter: str, x: float = -0.12, y: float = 1.03):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=19, fontweight="bold", va="top", ha="right")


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


def spearman_safe(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return np.nan
    try:
        return float(spearmanr(a[m], b[m]).correlation)
    except Exception:
        return np.nan


def mae_safe(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.mean(np.abs(a[m] - b[m]))) if m.sum() > 0 else np.nan


def rmse_safe(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2))) if m.sum() > 0 else np.nan


def r2_safe(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return np.nan
    aa = a[m]
    bb = b[m]
    sst = np.sum((aa - aa.mean()) ** 2)
    if sst < 1e-12:
        return np.nan
    sse = np.sum((aa - bb) ** 2)
    return float(1 - sse / sst)


def sample_points(x, y, n=50000, seed=42):
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    idx = np.where(m)[0]
    if len(idx) <= n:
        return x[idx], y[idx]
    rng = np.random.default_rng(seed)
    pick = rng.choice(idx, size=n, replace=False)
    return x[pick], y[pick]


def sample_values(y, max_points=700, seed=42):
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) <= max_points:
        return y
    rng = np.random.default_rng(seed)
    return rng.choice(y, size=max_points, replace=False)


def add_jitter(ax, xpos, y, color, seed=42, width=0.12, size=5.4, alpha=0.16, max_points=800):
    y = sample_values(y, max_points=max_points, seed=seed)
    if len(y) == 0:
        return
    rng = np.random.default_rng(seed)
    xx = xpos + rng.uniform(-width, width, size=len(y))
    ax.scatter(xx, y, s=size, color=color, alpha=alpha, linewidths=0, zorder=2)


def annotate_bar_values(
    ax,
    bars,
    fmt="{:.3f}",
    rotation=0,
    fontsize=9.3,
    color=C_BLACK,
    fontweight="bold",
):
    ymin, ymax = ax.get_ylim()
    yr = ymax - ymin if ymax > ymin else 1.0
    for rect in bars:
        h = rect.get_height()
        if not np.isfinite(h):
            continue
        x = rect.get_x() + rect.get_width() / 2.0
        if h >= 0:
            y = h + 0.012 * yr
            va = "bottom"
        else:
            y = h - 0.018 * yr
            va = "top"
        ax.text(
            x,
            y,
            fmt.format(h),
            ha="center",
            va=va,
            rotation=rotation,
            fontsize=fontsize,
            color=color,
            fontweight=fontweight,
            clip_on=False,
        )


def wrap_variant_label(v: str) -> str:
    mp = {
        "FullModel": "Full\nModel",
        "no_cond": "no\ncond",
        "no_rare_weight": "no_rare\nweight",
        "no_aux_edit_loss": "no_aux\nedit_loss",
        "phase13_only": "phase13\nonly",
        "phase3_only": "phase3\nonly",
        "shallow_xattn": "shallow\nxattn",
    }
    return mp.get(v, v)


def draw_box_scatter(ax, data_list, labels, colors, ylabel, title,
                     point_alpha: float = 0.16, point_size: float = 5.4):
    bp = ax.boxplot(
        data_list,
        widths=0.30,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color=C_BLACK, linewidth=1.7),
        whiskerprops=dict(color="#555555", linewidth=1.0),
        capprops=dict(color="#555555", linewidth=1.0),
        boxprops=dict(linewidth=1.0, edgecolor="#555555"),
        zorder=3,
    )
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.52)

    for i, (vals, c) in enumerate(zip(data_list, colors), start=1):
        vals = np.asarray(vals, dtype=float)
        add_jitter(ax, i, vals, c, seed=80 + i, alpha=point_alpha, size=point_size)
        med = float(np.nanmedian(vals)) if len(vals) else np.nan
        if np.isfinite(med):
            ax.text(
                i, med, f"{med:.3f}",
                ha="center", va="center",
                fontsize=9.3, color=C_BLACK, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=c, lw=1.0, alpha=0.97),
                zorder=5,
            )

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylabel(ylabel, fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=10)
    beautify(ax)


def fallback_tissue_from_project(project: str) -> str:
    if pd.isna(project):
        return "NA"
    x = str(project)
    return x.split("__", 1)[1].strip() if "__" in x and x.split("__", 1)[1].strip() else x


def get_tissue_display(meta: pd.DataFrame) -> pd.Series:
    tissue = meta["tissue"].astype(str).copy() if "tissue" in meta.columns else pd.Series(["NA"] * len(meta))
    bad = tissue.isin(["NA", "nan", "None", "", "UNKNOWN", "unknown"])
    if "project" in meta.columns:
        tissue.loc[bad] = meta["project"].map(fallback_tissue_from_project).astype(str).loc[bad]
    return tissue


def try_get_2d(npz_obj, names: Sequence[str], required=True):
    for n in names:
        if n in npz_obj:
            arr = np.asarray(npz_obj[n])
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D array for {n}, got shape {arr.shape}")
            return arr
    if required:
        raise KeyError(f"None of keys found: {names}")
    return None


def align_edit_arrays(y_true: np.ndarray, y_pred: np.ndarray, valid: np.ndarray):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    valid = np.asarray(valid)
    if y_true.ndim != 2 or y_pred.ndim != 2 or valid.ndim != 2:
        raise ValueError(
            "Editing targets, predictions, and validity masks must all be two-dimensional."
        )
    if not (y_true.shape == y_pred.shape == valid.shape):
        raise ValueError(
            "Editing array shape mismatch: "
            f"y_true={y_true.shape}, y_pred={y_pred.shape}, valid={valid.shape}. "
            "Refusing to truncate arrays because that can misalign samples or sites."
        )
    return tuple(np.asarray(x, dtype=np.float32) for x in (y_true, y_pred, valid))


def align_expr_arrays(y_true: np.ndarray, y_pred: np.ndarray):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 2 or y_pred.ndim != 2:
        raise ValueError("Expression targets and predictions must both be two-dimensional.")
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Expression array shape mismatch: y_true={y_true.shape}, y_pred={y_pred.shape}. "
            "Refusing to truncate arrays because that can misalign samples or genes."
        )
    return np.asarray(y_true, dtype=np.float32), np.asarray(y_pred, dtype=np.float32)


# =========================================================
# cache / split loading
# =========================================================
def load_cache_info(cache_dir: str) -> dict:
    with open(os.path.join(cache_dir, "cache_info.json"), "r") as f:
        return json.load(f)


def load_memmap_2d(path: str, shape: Tuple[int, int], dtype=np.float32):
    return np.memmap(path, dtype=dtype, mode="r", shape=shape)


def load_cached_matrices(cache_dir: str) -> Dict[str, np.ndarray]:
    info = load_cache_info(cache_dir)
    n, nE, nS = int(info["n"]), int(info["n_expr"]), int(info["n_site"])
    return {
        "X_expr_z": load_memmap_2d(os.path.join(cache_dir, "X_expr_z.dat"), (n, nE)),
        "X_a_logit_z": load_memmap_2d(os.path.join(cache_dir, "X_a_logit_z.dat"), (n, nS)),
        "Y_a_ratio": load_memmap_2d(os.path.join(cache_dir, "Y_a_ratio.dat"), (n, nS)),
        "Y_a_cov": load_memmap_2d(os.path.join(cache_dir, "Y_a_cov.dat"), (n, nS)),
        "Y_a_Acount": load_memmap_2d(os.path.join(cache_dir, "Y_a_Acount.dat"), (n, nS)),
        "Y_a_Bcount": load_memmap_2d(os.path.join(cache_dir, "Y_a_Bcount.dat"), (n, nS)),
        "A_valid_train": load_memmap_2d(os.path.join(cache_dir, "A_valid_train.dat"), (n, nS)),
        "A_valid_eval": load_memmap_2d(os.path.join(cache_dir, "A_valid_eval.dat"), (n, nS)),
        "cond_id": np.load(os.path.join(cache_dir, "cond_id.npy")),
    }


def load_split_indices(split_dir: str) -> Dict[str, np.ndarray]:
    return {
        "train": np.load(os.path.join(split_dir, "idx_train.npy")),
        "val": np.load(os.path.join(split_dir, "idx_val.npy")),
        "test": np.load(os.path.join(split_dir, "idx_test.npy")),
    }


def load_full_meta(split_dir: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(split_dir, "sample_meta.tsv"), sep="\t")
    for c in ["source", "project", "sample_type", "tissue", "tumor_or_disease"]:
        if c not in df.columns:
            df[c] = "NA"
        df[c] = df[c].astype(str)
    df["tissue_display"] = get_tissue_display(df)
    return df


# =========================================================
# metrics
# =========================================================
def compute_global_metrics_expr(
    y_true: np.ndarray, y_pred: np.ndarray, valid: Optional[np.ndarray] = None
) -> Dict[str, float]:
    y_true, y_pred = align_expr_arrays(y_true, y_pred)
    if valid is None:
        yt = y_true.ravel()
        yp = y_pred.ravel()
    else:
        valid = np.asarray(valid)
        if valid.shape != y_true.shape:
            raise ValueError(f"Expression target/mask shape mismatch: {y_true.shape} vs {valid.shape}")
        mask = valid > 0
        yt = y_true[mask]
        yp = y_pred[mask]
    return {
        "pearson": corr_safe(yt, yp),
        "spearman": spearman_safe(yt, yp),
        "mae": mae_safe(yt, yp),
        "rmse": rmse_safe(yt, yp),
        "r2": r2_safe(yt, yp),
    }


def compute_global_metrics_edit(y_true: np.ndarray, y_pred: np.ndarray, valid: np.ndarray) -> Dict[str, float]:
    y_true, y_pred, valid = align_edit_arrays(y_true, y_pred, valid)
    mask = valid > 0
    yt = y_true[mask]
    yp = y_pred[mask]
    return {
        "pearson": corr_safe(yt, yp),
        "spearman": spearman_safe(yt, yp),
        "mae": mae_safe(yt, yp),
        "rmse": rmse_safe(yt, yp),
        "r2": r2_safe(yt, yp),
    }


def compute_sample_metrics_expr(
    y_true: np.ndarray, y_pred: np.ndarray, valid: Optional[np.ndarray] = None
) -> pd.DataFrame:
    y_true, y_pred = align_expr_arrays(y_true, y_pred)
    if valid is not None:
        valid = np.asarray(valid)
        if valid.shape != y_true.shape:
            raise ValueError(f"Expression target/mask shape mismatch: {y_true.shape} vs {valid.shape}")
    rows = []
    for i in range(y_true.shape[0]):
        mask = np.ones(y_true.shape[1], dtype=bool) if valid is None else valid[i] > 0
        if mask.sum() < 3:
            rows.append({"sample_idx": i, "pearson": np.nan, "spearman": np.nan, "mae": np.nan, "rmse": np.nan, "r2": np.nan})
            continue
        yt = y_true[i, mask]
        yp = y_pred[i, mask]
        rows.append({
            "sample_idx": i,
            "pearson": corr_safe(yt, yp),
            "spearman": spearman_safe(yt, yp),
            "mae": mae_safe(yt, yp),
            "rmse": rmse_safe(yt, yp),
            "r2": r2_safe(yt, yp),
        })
    return pd.DataFrame(rows)


def compute_sample_metrics_edit(y_true: np.ndarray, y_pred: np.ndarray, valid: np.ndarray) -> pd.DataFrame:
    y_true, y_pred, valid = align_edit_arrays(y_true, y_pred, valid)
    rows = []
    for i in range(y_true.shape[0]):
        mask = valid[i] > 0
        if mask.sum() < 3:
            rows.append({"sample_idx": i, "pearson": np.nan, "spearman": np.nan, "mae": np.nan, "rmse": np.nan, "r2": np.nan})
            continue
        yt = y_true[i, mask]
        yp = y_pred[i, mask]
        rows.append({
            "sample_idx": i,
            "pearson": corr_safe(yt, yp),
            "spearman": spearman_safe(yt, yp),
            "mae": mae_safe(yt, yp),
            "rmse": rmse_safe(yt, yp),
            "r2": r2_safe(yt, yp),
        })
    return pd.DataFrame(rows)


def compute_feature_metrics(y_true: np.ndarray, y_pred: np.ndarray, valid: Optional[np.ndarray] = None) -> pd.DataFrame:
    if valid is not None:
        y_true, y_pred, valid = align_edit_arrays(y_true, y_pred, valid)
    else:
        y_true, y_pred = align_expr_arrays(y_true, y_pred)

    rows = []
    p = y_true.shape[1]
    for j in range(p):
        if valid is None:
            yt = y_true[:, j]
            yp = y_pred[:, j]
        else:
            mask = valid[:, j] > 0
            if mask.sum() < 3:
                rows.append({"feature_idx": j, "pearson": np.nan, "spearman": np.nan, "mae": np.nan, "rmse": np.nan, "r2": np.nan})
                continue
            yt = y_true[mask, j]
            yp = y_pred[mask, j]
        rows.append({
            "feature_idx": j,
            "pearson": corr_safe(yt, yp),
            "spearman": spearman_safe(yt, yp),
            "mae": mae_safe(yt, yp),
            "rmse": rmse_safe(yt, yp),
            "r2": r2_safe(yt, yp),
        })
    return pd.DataFrame(rows)


def attach_meta(df: pd.DataFrame, meta_df: pd.DataFrame, label: str, task: Optional[str] = None) -> pd.DataFrame:
    out = pd.concat([meta_df.reset_index(drop=True), df.reset_index(drop=True)], axis=1)
    out["benchmark"] = label
    if task is not None:
        out["task"] = task
    return out


# =========================================================
# benchmark models
# =========================================================
class GlobalMeanRegressor:
    def __init__(self):
        self.mean_ = None

    def fit(self, y_train: np.ndarray, valid: Optional[np.ndarray] = None):
        y_train = np.asarray(y_train, dtype=np.float32)
        if valid is None:
            self.mean_ = np.nanmean(y_train, axis=0).astype(np.float32)
            return self

        valid = np.asarray(valid) > 0
        if valid.shape != y_train.shape:
            raise ValueError(f"Training target/mask shape mismatch: {y_train.shape} vs {valid.shape}")
        good = valid & np.isfinite(y_train)
        count = good.sum(axis=0)
        total = np.where(good, y_train, 0.0).sum(axis=0)
        observed = y_train[good]
        fallback = float(observed.mean()) if observed.size else 0.0
        self.mean_ = np.divide(
            total,
            count,
            out=np.full(y_train.shape[1], fallback, dtype=np.float64),
            where=count > 0,
        ).astype(np.float32)
        return self

    def predict(self, n_samples: int) -> np.ndarray:
        return np.repeat(self.mean_[None, :], n_samples, axis=0)


class HierarchicalConditionMeanRegressor:
    def __init__(self, key_orders: Optional[List[List[str]]] = None):
        self.key_orders = key_orders
        self.maps_: Dict[Tuple[str, ...], Dict[Tuple[str, ...], np.ndarray]] = {}
        self.global_mean_: Optional[np.ndarray] = None

    def _key_from_meta(self, meta_df: pd.DataFrame, cols: Sequence[str]) -> List[Tuple[str, ...]]:
        arrs = [meta_df[c].astype(str).fillna("NA").tolist() for c in cols]
        return list(zip(*arrs))

    def fit(
        self,
        meta_train: pd.DataFrame,
        y_train: np.ndarray,
        valid: Optional[np.ndarray] = None,
    ):
        if self.key_orders is None:
            k1 = [c for c in ["source", "sample_type", "tissue_display", "tumor_or_disease"] if c in meta_train.columns]
            k2 = [c for c in ["source", "tissue_display"] if c in meta_train.columns]
            k3 = [c for c in ["source"] if c in meta_train.columns]
            self.key_orders = [k for k in [k1, k2, k3] if len(k) > 0]
        y_train = np.asarray(y_train, dtype=np.float32)
        if len(meta_train) != y_train.shape[0]:
            raise ValueError("Metadata and training targets have different sample counts.")
        if valid is not None:
            valid = np.asarray(valid) > 0
            if valid.shape != y_train.shape:
                raise ValueError(f"Training target/mask shape mismatch: {y_train.shape} vs {valid.shape}")
        self.global_mean_ = GlobalMeanRegressor().fit(y_train, valid=valid).mean_

        for cols in self.key_orders:
            keys = self._key_from_meta(meta_train, cols)
            bucket: Dict[Tuple[str, ...], List[int]] = {}
            for i, k in enumerate(keys):
                bucket.setdefault(tuple(k), []).append(i)
            means = {}
            for key, idx in bucket.items():
                if valid is None:
                    means[key] = np.nanmean(y_train[idx], axis=0).astype(np.float32)
                else:
                    yy = y_train[idx]
                    vv = valid[idx] & np.isfinite(yy)
                    count = vv.sum(axis=0)
                    total = np.where(vv, yy, 0.0).sum(axis=0)
                    means[key] = np.divide(
                        total,
                        count,
                        out=self.global_mean_.astype(np.float64).copy(),
                        where=count > 0,
                    ).astype(np.float32)
            self.maps_[tuple(cols)] = means
        return self

    def predict(self, meta_test: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(meta_test), len(self.global_mean_)), dtype=np.float32)
        for i in range(len(meta_test)):
            row = meta_test.iloc[i]
            chosen = None
            for cols in self.key_orders:
                key = tuple(str(row.get(c, "NA")) for c in cols)
                mp = self.maps_.get(tuple(cols), {})
                if key in mp:
                    chosen = mp[key]
                    break
            if chosen is None:
                chosen = self.global_mean_
            out[i] = chosen
        return out


@dataclass
class PCRRidgeModel:
    svd: TruncatedSVD
    coef_: np.ndarray
    intercept_: np.ndarray

    def predict(self, X: np.ndarray, cond: Optional[np.ndarray] = None) -> np.ndarray:
        Z = self.svd.transform(X).astype(np.float32)
        if cond is not None and cond.shape[1] > 0:
            Z = np.concatenate([Z, cond.astype(np.float32)], axis=1)
        return Z @ self.coef_ + self.intercept_


def fit_pcr_ridge(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    n_components=64,
    alpha=1.0,
    cond_train: Optional[np.ndarray] = None,
    valid_train: Optional[np.ndarray] = None,
) -> PCRRidgeModel:
    X_train = np.asarray(X_train, dtype=np.float32)
    Y_train = np.asarray(Y_train, dtype=np.float32)
    n_components = max(2, min(n_components, X_train.shape[0] - 1, X_train.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    Z = svd.fit_transform(X_train).astype(np.float32)
    if cond_train is not None and cond_train.shape[1] > 0:
        Z = np.concatenate([Z, np.asarray(cond_train, dtype=np.float32)], axis=1)
    if valid_train is None:
        z_mean = Z.mean(axis=0, keepdims=True)
        y_mean = Y_train.mean(axis=0, keepdims=True)
        Zc = Z - z_mean
        Yc = Y_train - y_mean
        p = Zc.shape[1]
        XtX = (Zc.T @ Zc).astype(np.float64)
        XtX.flat[::p + 1] += float(alpha)
        XtY = (Zc.T @ Yc).astype(np.float64)
        coef = np.linalg.solve(XtX, XtY).astype(np.float32)
        intercept = (y_mean - z_mean @ coef).ravel().astype(np.float32)
        return PCRRidgeModel(svd=svd, coef_=coef, intercept_=intercept)

    valid_train = np.asarray(valid_train) > 0
    if valid_train.shape != Y_train.shape:
        raise ValueError(f"Training target/mask shape mismatch: {Y_train.shape} vs {valid_train.shape}")

    p = Z.shape[1]
    n_targets = Y_train.shape[1]
    coef = np.zeros((p, n_targets), dtype=np.float32)
    intercept = GlobalMeanRegressor().fit(Y_train, valid=valid_train).mean_.copy()
    eye = np.eye(p, dtype=np.float64) * float(alpha)
    for j in range(n_targets):
        good = valid_train[:, j] & np.isfinite(Y_train[:, j])
        if good.sum() < 3:
            continue
        zj = Z[good].astype(np.float64)
        yj = Y_train[good, j].astype(np.float64)
        z_mean = zj.mean(axis=0)
        y_mean = float(yj.mean())
        zc = zj - z_mean
        yc = yj - y_mean
        try:
            coef_j = np.linalg.solve(zc.T @ zc + eye, zc.T @ yc)
        except np.linalg.LinAlgError:
            coef_j = np.linalg.lstsq(zc.T @ zc + eye, zc.T @ yc, rcond=None)[0]
        coef[:, j] = coef_j.astype(np.float32)
        intercept[j] = np.float32(y_mean - z_mean @ coef_j)
    return PCRRidgeModel(svd=svd, coef_=coef, intercept_=intercept)


# =========================================================
# summaries
# =========================================================
def load_phase_export_summary(phase_export_dir: Optional[str]) -> pd.DataFrame:
    if phase_export_dir is None:
        return pd.DataFrame()
    fp = os.path.join(phase_export_dir, "phase_export_summary.tsv")
    return pd.read_csv(fp, sep="\t") if os.path.exists(fp) else pd.DataFrame()


def load_ablation_variant_summary(ablation_root: Optional[str]) -> pd.DataFrame:
    rows = []
    if ablation_root is None or (not os.path.isdir(ablation_root)):
        return pd.DataFrame()
    for variant in sorted(os.listdir(ablation_root)):
        p = os.path.join(ablation_root, variant)
        if not os.path.isdir(p):
            continue
        fp = os.path.join(p, "metrics", "test_metrics_final.json")
        if not os.path.exists(fp):
            continue
        try:
            with open(fp, "r") as f:
                obj = json.load(f)
        except Exception:
            continue
        rows.append({
            "variant": variant,
            "recon_E_pearson": obj.get("recon", {}).get("E", {}).get("global_pearson", np.nan),
            "recon_E_rmse": obj.get("recon", {}).get("E", {}).get("global_rmse", np.nan),
            "recon_A_pearson": obj.get("recon", {}).get("A_ratio", {}).get("global_pearson", np.nan),
            "recon_A_rmse": obj.get("recon", {}).get("A_ratio", {}).get("global_rmse", np.nan),
            "a_from_e_A_pearson": obj.get("a_from_e", {}).get("A_ratio", {}).get("global_pearson", np.nan),
            "a_from_e_A_rmse": obj.get("a_from_e", {}).get("A_ratio", {}).get("global_rmse", np.nan),
            "e_from_a_E_pearson": obj.get("e_from_a", {}).get("E", {}).get("global_pearson", np.nan),
            "e_from_a_E_rmse": obj.get("e_from_a", {}).get("E", {}).get("global_rmse", np.nan),
            "final_ckpt_phase": obj.get("final_ckpt_phase", "NA"),
        })
    return pd.DataFrame(rows)


def aggregate_top_groups(df: pd.DataFrame, source: str, group_col: str, metric: str, topk: int, smaller_is_better: bool = False) -> pd.DataFrame:
    sub = df[df["source"] == source].copy()
    sub = sub[sub[group_col].notna()].copy()
    sub = sub[~sub[group_col].astype(str).isin(["NA", "nan", "None", "", "UNKNOWN", "unknown"])].copy()
    if len(sub) == 0:
        return pd.DataFrame(columns=["group", "median", "count"])

    agg = (
        sub.groupby(group_col)[metric]
        .agg(["median", "count"])
        .reset_index()
        .rename(columns={group_col: "group"})
    )
    agg = agg[agg["count"] >= 20].copy()
    if len(agg) == 0:
        return agg

    agg = agg.sort_values("median", ascending=smaller_is_better).head(min(topk, len(agg))).copy()
    return agg.reset_index(drop=True)


def summarize_source_performance(sample_edit_df: pd.DataFrame, sample_expr_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    full_edit = sample_edit_df[sample_edit_df["benchmark"] == "FullModel"].copy()
    full_expr = sample_expr_df[sample_expr_df["benchmark"] == "FullModel"].copy()
    for src in ["GTEx", "TCGA"]:
        se = full_edit.loc[full_edit["source"] == src, "pearson"].values
        sx = full_expr.loc[full_expr["source"] == src, "pearson"].values
        rows.append({
            "source": src,
            "editing_sample_pearson_median": np.nanmedian(se) if len(se) else np.nan,
            "editing_n": int(np.sum(full_edit["source"] == src)),
            "expression_sample_pearson_median": np.nanmedian(sx) if len(sx) else np.nan,
            "expression_n": int(np.sum(full_expr["source"] == src)),
        })
    return pd.DataFrame(rows)


# =========================================================
# plotting panels
# =========================================================
def grouped_bar_panel(
    ax,
    sub_df: pd.DataFrame,
    label_col: str,
    metrics: List[str],
    colors: Dict[str, str],
    title: str,
    ylim: Optional[Tuple[float, float]] = None,
    add_zero_line: bool = False,
    annotation_fontsize: float = 9.3,
    annotation_color: str = C_BLACK,
):
    labels = sub_df[label_col].tolist()
    x = np.arange(len(metrics))
    width = min(0.86 / max(len(labels), 1), 0.36)
    all_bars = []

    for i, (_, row) in enumerate(sub_df.iterrows()):
        vals = [row[m] for m in metrics]
        pos = x + (i - (len(labels) - 1) / 2) * width
        bars = ax.bar(
            pos,
            vals,
            width=width,
            color=colors.get(row[label_col], C_FULL),
            edgecolor="#4A4A4A",
            linewidth=0.8,
            alpha=0.93,
            label=row[label_col],
        )
        all_bars.extend(bars)

    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_DISPLAY[m] for m in metrics], fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=10)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if add_zero_line:
        ax.axhline(0, color="#777777", linewidth=0.9)
    beautify(ax)
    annotate_bar_values(ax, all_bars, rotation=0, fontsize=annotation_fontsize, color=annotation_color)


def line_phase_panel(ax, sub_df: pd.DataFrame, endpoint: str, metric: str, title: str):
    sub = sub_df[sub_df["endpoint"] == endpoint].copy()
    x = np.arange(len(PHASE_ORDER))

    if endpoint == "Editing":
        lines = [("Recon", C_EDIT_RECON), ("A from E", C_AFROME)]
    else:
        lines = [("Recon", C_EXPR_RECON), ("E from A", C_EFROMA)]

    all_vals = []
    handles = []
    labels = []

    for mode, col in lines:
        ss = sub[sub["mode"] == mode].set_index("checkpoint").reindex(PHASE_ORDER)
        if len(ss) == 0:
            continue

        vals = ss[metric].values.astype(float)
        all_vals.extend([v for v in vals if np.isfinite(v)])

        h, = ax.plot(
            x,
            vals,
            marker="o",
            ms=6.2,
            lw=2.4,
            color=col,
            markerfacecolor=col,
            markeredgecolor=col,
            label=mode,
        )
        handles.append(h)
        labels.append(mode)

        delta = np.ptp(vals[np.isfinite(vals)]) if np.isfinite(vals).sum() else 1.0
        delta = max(1e-6, delta)

        for xi, yi in zip(x, vals):
            if np.isfinite(yi):
                ax.text(
                    xi,
                    yi + 0.018 * delta,
                    f"{yi:.3f}",
                    color=C_DEEPRED,
                    fontsize=10.0,
                    fontweight="bold",
                    ha="center",
                    va="bottom",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(PHASE_LABELS, rotation=0, ha="center", fontweight="bold")
    ax.set_ylabel(METRIC_DISPLAY[metric], fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=10)

    if len(all_vals):
        lo, hi = min(all_vals), max(all_vals)
        pad = max((hi - lo) * 0.20, 0.0035)
        ax.set_ylim(lo - pad, hi + pad)

    beautify(ax)
    ax.legend(handles, labels, frameon=False, ncol=2, loc="upper right")


def plot_density_scatter(ax, x, y, color, xlabel, ylabel, title,
                         diag=True, xlim=None, ylim=None, n=15000, seed=42,
                         annotate_text=None, curve=True):
    xx, yy = sample_points(x, y, n=n, seed=seed)
    ax.scatter(xx, yy, s=7.2, color=color, alpha=0.07, linewidths=0, rasterized=True)
    if curve and len(xx) > 50:
        order = np.argsort(xx)
        xs, ys = [], []
        win = max(100, len(xx) // 55)
        for i in range(0, len(xx) - win + 1, win):
            sl = order[i:i + win]
            xs.append(np.median(xx[sl]))
            ys.append(np.median(yy[sl]))
        if len(xs) > 3:
            ax.plot(xs, ys, color=C_BLACK, lw=2.0)
    if diag:
        if xlim is not None and ylim is not None:
            mn = max(xlim[0], ylim[0])
            mx = min(xlim[1], ylim[1])
        else:
            mn = float(np.nanpercentile(np.concatenate([xx, yy]), 1.0))
            mx = float(np.nanpercentile(np.concatenate([xx, yy]), 99.0))
        ax.plot([mn, mx], [mn, mx], "--", color=C_BLACK, lw=1.3)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel, fontweight="bold")
    ax.set_ylabel(ylabel, fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=10)
    beautify(ax)
    if annotate_text is not None:
        ax.text(
            0.04,
            0.96,
            annotate_text,
            transform=ax.transAxes,
            va="top",
            bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="none", alpha=0.90),
            fontsize=10.0,
        )


def horizontal_group_bar(ax, agg: pd.DataFrame, title: str, xlabel: str, color: str, smaller_is_better=False):
    if len(agg) == 0:
        ax.axis("off")
        return

    dat = agg.copy()
    dat["label"] = dat.apply(lambda r: f"{r['group']} (n={int(r['count'])})", axis=1)
    dat = dat.sort_values("median", ascending=not smaller_is_better).reset_index(drop=True)
    y = np.arange(len(dat))
    vals = dat["median"].values.astype(float)

    positive_vals = vals[vals > 0]
    if len(positive_vals) == 0:
        xmin = 1e-4
    else:
        xmin = max(np.min(positive_vals) * 0.75, 1e-4)

    widths = np.maximum(vals - xmin, 1e-8)

    bars = ax.barh(
        y,
        widths,
        left=xmin,
        color=color,
        edgecolor="#4A4A4A",
        linewidth=0.8,
        alpha=0.92
    )
    ax.set_yticks(y)
    ax.set_yticklabels(dat["label"].tolist(), fontweight="bold")
    ax.set_xlabel(xlabel, fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=10)
    beautify(ax, grid_y=False, grid_x=True)
    ax.invert_yaxis()

    xmax = max(np.max(vals) * 1.18, xmin * 1.5)
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ax.xaxis.set_major_formatter(ScalarFormatter())

    for rect, val in zip(bars, vals):
        txt_x = val * 1.02
        ax.text(
            txt_x,
            rect.get_y() + rect.get_height() / 2.0,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color=C_BLACK,
        )


# =========================================================
# figures
# =========================================================
def plot_mode_reference(global_model_df: pd.DataFrame, out_prefix: str):
    fig = plt.figure(figsize=(14.8, 9.9))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.18, hspace=0.30)

    edit_mode_colors = {
        "Editing Recon": C_EDIT_RECON,
        "A from E": C_AFROME,
    }
    expr_mode_colors = {
        "Expression Recon": C_EXPR_RECON,
        "E from A": C_EFROMA,
    }

    ax = fig.add_subplot(gs[0, 0])
    sub = global_model_df[global_model_df["task"] == "Editing"].copy().reset_index(drop=True)
    sub["mode_label"] = sub["mode"].map({
        "Recon": "Editing Recon",
        "A from E": "A from E",
    })
    grouped_bar_panel(
        ax, sub, "mode_label", ["pearson", "spearman", "r2"],
        edit_mode_colors,
        "Editing endpoint: Recon vs A from E",
        ylim=(0.0, 1.04)
    )
    ax.set_ylabel("Metric value", fontweight="bold")
    add_panel_letter(ax, "A")

    ax = fig.add_subplot(gs[0, 1])
    sub = global_model_df[global_model_df["task"] == "Expression"].copy().reset_index(drop=True)
    sub["mode_label"] = sub["mode"].map({
        "Recon": "Expression Recon",
        "E from A": "E from A",
    })
    grouped_bar_panel(
        ax, sub, "mode_label", ["pearson", "spearman", "r2"],
        expr_mode_colors,
        "Expression endpoint: Recon vs E from A",
        ylim=(-0.06, 1.04),
        add_zero_line=True
    )
    add_panel_letter(ax, "B")

    ax = fig.add_subplot(gs[1, 0])
    sub = global_model_df[global_model_df["task"] == "Editing"].copy().reset_index(drop=True)
    sub["mode_label"] = sub["mode"].map({
        "Recon": "Editing Recon",
        "A from E": "A from E",
    })
    grouped_bar_panel(
        ax, sub, "mode_label", ["mae", "rmse"],
        edit_mode_colors,
        "Editing endpoint: error metrics",
        ylim=(0.010, 0.0345)
    )
    ax.set_ylabel("Metric value", fontweight="bold")
    add_panel_letter(ax, "C")

    ax = fig.add_subplot(gs[1, 1])
    sub = global_model_df[global_model_df["task"] == "Expression"].copy().reset_index(drop=True)
    sub["mode_label"] = sub["mode"].map({
        "Recon": "Expression Recon",
        "E from A": "E from A",
    })
    grouped_bar_panel(
        ax, sub, "mode_label", ["mae", "rmse"],
        expr_mode_colors,
        "Expression endpoint: error metrics",
        ylim=(0.54, 0.82)
    )
    add_panel_letter(ax, "D")

    handles = [
        Patch(facecolor=C_EDIT_RECON, edgecolor="#4A4A4A", label="Editing Recon"),
        Patch(facecolor=C_AFROME, edgecolor="#4A4A4A", label="A from E"),
        Patch(facecolor=C_EXPR_RECON, edgecolor="#4A4A4A", label="Expression Recon"),
        Patch(facecolor=C_EFROMA, edgecolor="#4A4A4A", label="E from A"),
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02)
    )

    savefig_both(fig, out_prefix)


def plot_benchmark_overview(global_df: pd.DataFrame, out_prefix: str):
    fig = plt.figure(figsize=(15.6, 10.8))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.18, hspace=0.30)

    def prep(task: str):
        sub = global_df[(global_df["task"] == task) & (global_df["benchmark"].isin(MODEL_ORDER))].copy()
        sub["benchmark"] = pd.Categorical(sub["benchmark"], MODEL_ORDER, ordered=True)
        return sub.sort_values("benchmark").reset_index(drop=True)

    ax = fig.add_subplot(gs[0, 0])
    sub = prep("Editing")
    grouped_bar_panel(
        ax, sub, "benchmark", ["pearson", "spearman", "r2"], MODEL_COLOR,
        "A from E benchmark: correlation metrics", ylim=(0.0, 1.02),
        annotation_fontsize=8.2, annotation_color=C_BLACK
    )
    ax.set_ylabel("Metric value", fontweight="bold")
    add_panel_letter(ax, "A")

    ax = fig.add_subplot(gs[0, 1])
    sub = prep("Expression")
    grouped_bar_panel(
        ax, sub, "benchmark", ["pearson", "spearman", "r2"], MODEL_COLOR,
        "E from A benchmark: correlation metrics", ylim=(-0.24, 1.02), add_zero_line=True,
        annotation_fontsize=8.2, annotation_color=C_BLACK
    )
    add_panel_letter(ax, "B")

    ax = fig.add_subplot(gs[1, 0])
    sub = prep("Editing")
    grouped_bar_panel(
        ax, sub, "benchmark", ["mae", "rmse"], MODEL_COLOR,
        "A from E benchmark: error metrics", ylim=(0.0, 0.09),
        annotation_fontsize=8.2, annotation_color=C_BLACK
    )
    ax.set_ylabel("Metric value", fontweight="bold")
    add_panel_letter(ax, "C")

    ax = fig.add_subplot(gs[1, 1])
    sub = prep("Expression")
    grouped_bar_panel(
        ax, sub, "benchmark", ["mae", "rmse"], MODEL_COLOR,
        "E from A benchmark: error metrics", ylim=(0.58, 0.93),
        annotation_fontsize=8.2, annotation_color=C_BLACK
    )
    add_panel_letter(ax, "D")

    legend_handles = [Patch(facecolor=MODEL_COLOR[m], edgecolor="#4A4A4A", label=m) for m in BENCH_LEGEND_ORDER]
    fig.legend(
        handles=legend_handles,
        frameon=False,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02)
    )

    savefig_both(fig, out_prefix)


def plot_distribution_comparison(sample_edit: pd.DataFrame, sample_expr: pd.DataFrame,
                                 feature_edit: pd.DataFrame, feature_expr: pd.DataFrame,
                                 out_prefix: str):
    keep = [m for m in MODEL_ORDER if m in sample_edit["benchmark"].unique()]
    fig = plt.figure(figsize=(18.6, 11.9))
    gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.18, hspace=0.30)

    legend_handles = [Patch(facecolor=MODEL_COLOR[m], edgecolor="#555555", label=m) for m in BENCH_LEGEND_ORDER if m in keep]
    fig.legend(
        handles=legend_handles,
        frameon=False,
        ncol=len(legend_handles),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02)
    )

    ax = fig.add_subplot(gs[0, 0])
    draw_box_scatter(
        ax,
        [sample_edit.loc[sample_edit["benchmark"] == m, "pearson"].values for m in keep],
        [f"{m}\n(n={sample_edit.loc[sample_edit['benchmark'] == m].shape[0]:,})" for m in keep],
        [MODEL_COLOR[m] for m in keep],
        "Per-sample Pearson r",
        "Editing performance across samples",
    )
    add_panel_letter(ax, "A")

    ax = fig.add_subplot(gs[0, 1])
    draw_box_scatter(
        ax,
        [sample_expr.loc[sample_expr["benchmark"] == m, "pearson"].values for m in keep],
        [f"{m}\n(n={sample_expr.loc[sample_expr['benchmark'] == m].shape[0]:,})" for m in keep],
        [MODEL_COLOR[m] for m in keep],
        "Per-sample Pearson r",
        "Expression performance across samples",
    )
    add_panel_letter(ax, "B")

    dark_map = {
        "GlobalMean": C_MEAN_DARK,
        "CondMean": C_COND_DARK,
        "PCR64": C_PCR_DARK,
        "PCR64+Cond": C_PCRC_DARK,
        "FullModel": C_FULL_DARK,
    }
    ax = fig.add_subplot(gs[0, 2])
    draw_box_scatter(
        ax,
        [feature_edit.loc[feature_edit["benchmark"] == m, "rmse"].values for m in keep],
        [f"{m}\n(n={feature_edit.loc[feature_edit['benchmark'] == m].shape[0]:,})" for m in keep],
        [dark_map[m] for m in keep],
        "Per-site RMSE",
        "Editing performance across sites",
        point_alpha=0.24,
        point_size=5.8,
    )
    add_panel_letter(ax, "C")

    ax = fig.add_subplot(gs[1, 0])
    draw_box_scatter(
        ax,
        [feature_expr.loc[feature_expr["benchmark"] == m, "rmse"].values for m in keep],
        [f"{m}\n(n={feature_expr.loc[feature_expr['benchmark'] == m].shape[0]:,})" for m in keep],
        [MODEL_COLOR[m] for m in keep],
        "Per-gene RMSE",
        "Expression performance across genes",
        point_alpha=0.18,
        point_size=5.4,
    )
    add_panel_letter(ax, "D")

    ax = fig.add_subplot(gs[1, 1])
    baseline_name = "PCR64+Cond" if "PCR64+Cond" in set(sample_edit["benchmark"]) else None
    if baseline_name is None:
        cand = (
            sample_edit[sample_edit["benchmark"].isin(["GlobalMean", "CondMean", "PCR64", "PCR64+Cond"])]
            .groupby("benchmark")["pearson"].median().sort_values(ascending=False)
        )
        baseline_name = cand.index[0] if len(cand) else None

    if baseline_name is not None and "FullModel" in set(sample_edit["benchmark"]):
        base = sample_edit[sample_edit["benchmark"] == baseline_name][["sample_idx", "pearson"]].rename(columns={"pearson": "baseline_pearson"})
        full = sample_edit[sample_edit["benchmark"] == "FullModel"][["sample_idx", "pearson"]].rename(columns={"pearson": "fullmodel_pearson"})
        pair = pd.merge(base, full, on="sample_idx", how="inner")

        x = pair["baseline_pearson"].values
        y = pair["fullmodel_pearson"].values

        xx, yy = sample_points(x, y, n=2400, seed=123)
        ax.scatter(xx, yy, s=13, color=C_FULL, alpha=0.16, linewidths=0)

        mn = max(0.35, float(np.nanpercentile(np.concatenate([xx, yy]), 1.0)))
        mx = min(1.0, float(np.nanpercentile(np.concatenate([xx, yy]), 99.6)))
        ax.plot([mn, mx], [mn, mx], "--", color=C_BLACK, lw=1.2)

        if len(xx) > 50:
            order = np.argsort(xx)
            xs, ys = [], []
            win = max(80, len(xx) // 55)
            for i in range(0, len(xx) - win + 1, win):
                sl = order[i:i + win]
                xs.append(np.median(xx[sl]))
                ys.append(np.median(yy[sl]))
            if len(xs) > 3:
                ax.plot(xs, ys, color=C_BLACK, lw=1.8)

        ax.set_xlim(0.35, 1.0)
        ax.set_ylim(0.35, 1.0)
        ax.set_xlabel(f"{baseline_name} per-sample Pearson r", fontweight="bold")
        ax.set_ylabel("FullModel per-sample Pearson r", fontweight="bold")
        ax.set_title(f"Editing: {baseline_name} baseline vs FullModel", fontweight="bold", pad=10)
        ax.text(
            0.04,
            0.96,
            f"r = {corr_safe(x, y):.3f}\nN = {np.isfinite(x).sum():,}",
            transform=ax.transAxes,
            va="top",
            bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="none", alpha=0.90),
            fontsize=10.0,
        )
        beautify(ax)
    else:
        ax.axis("off")
    add_panel_letter(ax, "E")

    ax = fig.add_subplot(gs[1, 2])
    if baseline_name is not None and "FullModel" in set(sample_edit["benchmark"]):
        base = sample_edit[sample_edit["benchmark"] == baseline_name][["sample_idx", "source", "pearson"]].rename(columns={"pearson": "baseline_pearson"})
        full = sample_edit[sample_edit["benchmark"] == "FullModel"][["sample_idx", "source", "pearson"]].rename(columns={"pearson": "fullmodel_pearson"})
        delta = pd.merge(base, full, on="sample_idx", how="inner", suffixes=("_base", "_full"))
        delta["source"] = delta["source_full"].astype(str)
        delta["delta_pearson"] = delta["fullmodel_pearson"] - delta["baseline_pearson"]

        vals = [delta.loc[delta["source"] == s, "delta_pearson"].values for s in ["GTEx", "TCGA"]]
        draw_box_scatter(
            ax,
            vals,
            [f"GTEx\n(n={np.sum(delta['source'] == 'GTEx'):,})", f"TCGA\n(n={np.sum(delta['source'] == 'TCGA'):,})"],
            [C_GTEX, C_TCGA],
            "Δ Pearson r (FullModel - baseline)",
            f"Editing gain over {baseline_name} by source",
            point_alpha=0.20,
            point_size=5.2,
        )
        ax.axhline(0, color="#666666", linestyle="--", linewidth=1.0)
    else:
        ax.axis("off")
    add_panel_letter(ax, "F")

    savefig_both(fig, out_prefix)


def plot_stratified_performance(sample_edit: pd.DataFrame, sample_expr: pd.DataFrame,
                                out_prefix: str, topk: int = 5):
    fig = plt.figure(figsize=(17.2, 12.2))
    gs = gridspec.GridSpec(3, 2, figure=fig, wspace=0.25, hspace=0.34)

    full_edit = sample_edit[sample_edit["benchmark"] == "FullModel"].copy()
    full_expr = sample_expr[sample_expr["benchmark"] == "FullModel"].copy()

    ax = fig.add_subplot(gs[0, 0])
    vals = [full_edit.loc[full_edit["source"] == s, "pearson"].values for s in ["GTEx", "TCGA"]]
    draw_box_scatter(
        ax,
        vals,
        [f"GTEx\n(n={np.sum(full_edit['source'] == 'GTEx'):,})", f"TCGA\n(n={np.sum(full_edit['source'] == 'TCGA'):,})"],
        [C_GTEX, C_TCGA],
        "Per-sample editing Pearson r",
        "Editing by source",
        point_alpha=0.18,
    )
    add_panel_letter(ax, "A")

    ax = fig.add_subplot(gs[0, 1])
    vals = [full_expr.loc[full_expr["source"] == s, "pearson"].values for s in ["GTEx", "TCGA"]]
    draw_box_scatter(
        ax,
        vals,
        [f"GTEx\n(n={np.sum(full_expr['source'] == 'GTEx'):,})", f"TCGA\n(n={np.sum(full_expr['source'] == 'TCGA'):,})"],
        [C_GTEX, C_TCGA],
        "Per-sample expression Pearson r",
        "Expression by source",
        point_alpha=0.18,
    )
    add_panel_letter(ax, "B")

    gtex_edit = aggregate_top_groups(full_edit, "GTEx", "tissue_display", "pearson", topk, smaller_is_better=False)
    tcga_edit = aggregate_top_groups(full_edit, "TCGA", "project", "pearson", topk, smaller_is_better=False)
    gtex_expr = aggregate_top_groups(full_expr, "GTEx", "tissue_display", "rmse", topk, smaller_is_better=True)
    tcga_expr = aggregate_top_groups(full_expr, "TCGA", "project", "rmse", topk, smaller_is_better=True)

    ax = fig.add_subplot(gs[1, 0])
    horizontal_group_bar(ax, gtex_edit, "Top GTEx tissues: editing Pearson", "Median Pearson r (log scale)", C_DARKBLUE, smaller_is_better=False)
    add_panel_letter(ax, "C")

    ax = fig.add_subplot(gs[1, 1])
    horizontal_group_bar(ax, tcga_edit, "Top TCGA projects: editing Pearson", "Median Pearson r (log scale)", C_DARKROSE, smaller_is_better=False)
    add_panel_letter(ax, "D")

    ax = fig.add_subplot(gs[2, 0])
    horizontal_group_bar(ax, gtex_expr, "Top GTEx tissues: expression RMSE", "Median RMSE (log scale)", C_DARKTEAL, smaller_is_better=True)
    add_panel_letter(ax, "E")

    ax = fig.add_subplot(gs[2, 1])
    horizontal_group_bar(ax, tcga_expr, "Top TCGA projects: expression RMSE", "Median RMSE (log scale)", C_DARKSAND, smaller_is_better=True)
    add_panel_letter(ax, "F")

    savefig_both(fig, out_prefix)


def plot_error_patterns(y_edit, p_edit, y_expr, p_expr, a_valid, meta_test, out_prefix: str):
    y_edit, p_edit, a_valid = align_edit_arrays(y_edit, p_edit, a_valid)

    fig = plt.figure(figsize=(17.2, 11.5))
    gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.20, hspace=0.30)

    mask = a_valid > 0
    x_edit = y_edit[mask]
    y_edit_pred = p_edit[mask]

    ax = fig.add_subplot(gs[0, 0])
    txt = (
        f"Pearson = {corr_safe(x_edit, y_edit_pred):.3f}\n"
        f"Spearman = {spearman_safe(x_edit, y_edit_pred):.3f}\n"
        f"MAE = {mae_safe(x_edit, y_edit_pred):.3f}\n"
        f"RMSE = {rmse_safe(x_edit, y_edit_pred):.3f}\n"
        f"N = {np.isfinite(x_edit).sum():,}"
    )
    plot_density_scatter(
        ax, x_edit, y_edit_pred, C_FULL,
        "Observed editing ratio", "Predicted editing ratio",
        "Editing prediction (A from E)",
        diag=True, xlim=(0.0, 1.0), ylim=(0.0, 1.0),
        n=12000, seed=101, annotate_text=txt, curve=True
    )
    add_panel_letter(ax, "A")

    ax = fig.add_subplot(gs[0, 1])
    txt = (
        f"Pearson = {corr_safe(y_expr.ravel(), p_expr.ravel()):.3f}\n"
        f"Spearman = {spearman_safe(y_expr.ravel(), p_expr.ravel()):.3f}\n"
        f"MAE = {mae_safe(y_expr.ravel(), p_expr.ravel()):.3f}\n"
        f"RMSE = {rmse_safe(y_expr.ravel(), p_expr.ravel()):.3f}\n"
        f"N = {np.isfinite(y_expr).sum():,}"
    )
    xlim = tuple(np.nanpercentile(y_expr.ravel(), [0.5, 99.5]))
    ylim = tuple(np.nanpercentile(p_expr.ravel(), [0.5, 99.5]))
    plot_density_scatter(
        ax, y_expr.ravel(), p_expr.ravel(), C_BLUE_PT,
        "Observed expression", "Predicted expression",
        "Expression prediction (E from A)",
        diag=True, xlim=xlim, ylim=ylim,
        n=15000, seed=102, annotate_text=txt, curve=True
    )
    add_panel_letter(ax, "B")

    ax = fig.add_subplot(gs[0, 2])
    eps = 1e-6
    xlog = np.log((x_edit + eps) / np.clip(1 - x_edit + eps, eps, None))
    ylog = np.log((y_edit_pred + eps) / np.clip(1 - y_edit_pred + eps, eps, None))
    xlim = tuple(np.nanpercentile(xlog, [0.2, 99.8]))
    ylim = tuple(np.nanpercentile(ylog, [0.2, 99.8]))
    txt = (
        f"Pearson = {corr_safe(xlog, ylog):.3f}\n"
        f"Spearman = {spearman_safe(xlog, ylog):.3f}\n"
        f"MAE = {mae_safe(xlog, ylog):.3f}\n"
        f"RMSE = {rmse_safe(xlog, ylog):.3f}"
    )
    plot_density_scatter(
        ax, xlog, ylog, C_ORANGE_PT,
        "Observed editing logit", "Predicted editing logit",
        "Editing prediction on logit scale",
        diag=True, xlim=xlim, ylim=ylim,
        n=12000, seed=103, annotate_text=txt, curve=True
    )
    add_panel_letter(ax, "C")

    ax = fig.add_subplot(gs[1, 0])
    xe, ye = sample_points(x_edit, np.abs(x_edit - y_edit_pred), n=12000, seed=104)
    ax.scatter(xe, ye, s=7.0, color=C_FULL, alpha=0.08, linewidths=0, rasterized=True)
    order = np.argsort(xe)
    xs, ys = [], []
    win = max(90, len(xe) // 55)
    for i in range(0, len(xe) - win + 1, win):
        sl = order[i:i + win]
        xs.append(np.median(xe[sl]))
        ys.append(np.median(ye[sl]))
    if len(xs) > 3:
        ax.plot(xs, ys, color=C_BLACK, lw=2.0)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Observed editing ratio", fontweight="bold")
    ax.set_ylabel("Absolute error |obs-pred|", fontweight="bold")
    ax.set_title("Editing residual pattern", fontweight="bold", pad=10)
    beautify(ax)
    ax.text(
        0.04, 0.96,
        f"Median abs error = {np.nanmedian(ye):.3f}\nCorr(obs, abs err) = {corr_safe(xe, ye):.3f}",
        transform=ax.transAxes,
        va="top",
        bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="none", alpha=0.90),
        fontsize=10.0,
    )
    add_panel_letter(ax, "D")

    ax = fig.add_subplot(gs[1, 1])
    expr_x, expr_abs = sample_points(y_expr.ravel(), np.abs(y_expr.ravel() - p_expr.ravel()), n=15000, seed=105)
    ax.scatter(expr_x, expr_abs, s=6.6, color=C_BLUE_PT, alpha=0.055, linewidths=0, rasterized=True)
    order = np.argsort(expr_x)
    xs, ys = [], []
    win = max(100, len(expr_x) // 60)
    for i in range(0, len(expr_x) - win + 1, win):
        sl = order[i:i + win]
        xs.append(np.median(expr_x[sl]))
        ys.append(np.median(expr_abs[sl]))
    if len(xs) > 3:
        ax.plot(xs, ys, color=C_BLACK, lw=2.0)
    ax.set_xlabel("Observed expression", fontweight="bold")
    ax.set_ylabel("Absolute error |obs-pred|", fontweight="bold")
    ax.set_title("Expression residual pattern", fontweight="bold", pad=10)
    beautify(ax)
    ax.text(
        0.04, 0.96,
        f"Median abs error = {np.nanmedian(expr_abs):.3f}\nCorr(obs, abs err) = {corr_safe(expr_x, expr_abs):.3f}",
        transform=ax.transAxes,
        va="top",
        bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="none", alpha=0.90),
        fontsize=10.0,
    )
    add_panel_letter(ax, "E")

    ax = fig.add_subplot(gs[1, 2])
    sample_perf = compute_sample_metrics_edit(y_edit, p_edit, a_valid)
    nmeta = min(len(sample_perf), len(meta_test))
    df_cov = pd.DataFrame({
        "valid_sites": (a_valid > 0).sum(axis=1)[:nmeta],
        "a_pearson": sample_perf["pearson"].values[:nmeta],
        "source": meta_test["source"].astype(str).values[:nmeta],
    })
    med_texts = []
    for src, col, seed in [("GTEx", C_GTEX_DARK, 106), ("TCGA", C_TCGA_DARK, 107)]:
        sub = df_cov[df_cov["source"] == src]
        if len(sub) == 0:
            continue
        xs, ys = sample_points(sub["valid_sites"].values, sub["a_pearson"].values, n=1000, seed=seed)
        ax.scatter(xs, ys, s=12, alpha=0.32, color=col, label=src, linewidths=0)
        med_texts.append(f"{src} median r = {np.nanmedian(sub['a_pearson']):.3f}")
    ax.set_xlabel("Number of valid editing sites per sample", fontweight="bold")
    ax.set_ylabel("Per-sample editing Pearson r", fontweight="bold")
    ax.set_title("Coverage dependence of editing performance", fontweight="bold", pad=10)
    beautify(ax)
    ax.legend(frameon=False)
    ax.text(
        0.04, 0.08,
        "\n".join(med_texts),
        transform=ax.transAxes,
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="none", alpha=0.88),
        fontsize=9.8,
    )
    add_panel_letter(ax, "F")

    savefig_both(fig, out_prefix)


def plot_phase_checkpoint_comparison(phase_export_df: pd.DataFrame, out_prefix: str):
    fig = plt.figure(figsize=(15.8, 10.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.18, hspace=0.30)

    if len(phase_export_df) == 0:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "No phase checkpoint summary found", ha="center", va="center",
                fontsize=16, fontweight="bold", transform=ax.transAxes)
        savefig_both(fig, out_prefix)
        return

    phase_export_df = phase_export_df.copy()
    phase_export_df["checkpoint"] = pd.Categorical(phase_export_df["checkpoint"], PHASE_ORDER, ordered=True)
    phase_export_df = phase_export_df.sort_values("checkpoint")

    ax = fig.add_subplot(gs[0, 0])
    line_phase_panel(ax, phase_export_df, "Editing", "pearson", "Phase checkpoint comparison: editing Pearson")
    add_panel_letter(ax, "A")

    ax = fig.add_subplot(gs[0, 1])
    line_phase_panel(ax, phase_export_df, "Expression", "pearson", "Phase checkpoint comparison: expression Pearson")
    add_panel_letter(ax, "B")

    ax = fig.add_subplot(gs[1, 0])
    line_phase_panel(ax, phase_export_df, "Editing", "rmse", "Phase checkpoint comparison: editing RMSE")
    add_panel_letter(ax, "C")

    ax = fig.add_subplot(gs[1, 1])
    line_phase_panel(ax, phase_export_df, "Expression", "rmse", "Phase checkpoint comparison: expression RMSE")
    add_panel_letter(ax, "D")

    savefig_both(fig, out_prefix)


def plot_ablation_variants(ablation_df: pd.DataFrame, full_row: Dict[str, float], out_prefix: str):
    fig = plt.figure(figsize=(16.4, 10.9))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.18, hspace=0.30)

    df = ablation_df.copy() if len(ablation_df) > 0 else pd.DataFrame()
    if full_row is not None:
        df = pd.concat([pd.DataFrame([full_row]), df], axis=0, ignore_index=True)
    if len(df) == 0:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "No ablation results found", ha="center", va="center",
                fontsize=16, fontweight="bold", transform=ax.transAxes)
        savefig_both(fig, out_prefix)
        return

    order = ["FullModel", "no_cond", "no_rare_weight", "no_aux_edit_loss", "phase13_only", "phase3_only", "shallow_xattn"]
    order = [x for x in order if x in df["variant"].tolist()]
    df["variant"] = pd.Categorical(df["variant"], order, ordered=True)
    df = df.sort_values("variant").reset_index(drop=True)
    x = np.arange(len(df))
    colors = [VARIANT_COLOR.get(v, C_TCGA) for v in df["variant"].astype(str)]
    labels = [wrap_variant_label(v) for v in df["variant"].astype(str)]

    def variant_panel(ax, col, title, ylim=None):
        bars = ax.bar(x, df[col].values, color=colors, edgecolor="#555555", linewidth=0.8, alpha=0.93)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontweight="bold")
        if "pearson" in col:
            ax.set_ylabel("Test Pearson r", fontweight="bold")
        else:
            ax.set_ylabel("Test RMSE", fontweight="bold")
        ax.set_title(title, fontweight="bold", pad=10)
        if ylim is not None:
            ax.set_ylim(*ylim)
        beautify(ax)
        annotate_bar_values(ax, bars, rotation=0, fontsize=9.1, color=C_BLACK)

    amin = float(np.nanmin(df["a_from_e_A_pearson"].values))
    amax = float(np.nanmax(df["a_from_e_A_pearson"].values))
    armse_min = float(np.nanmin(df["a_from_e_A_rmse"].values))
    armse_max = float(np.nanmax(df["a_from_e_A_rmse"].values))
    epear_min = float(np.nanmin(df["e_from_a_E_pearson"].values))
    epear_max = float(np.nanmax(df["e_from_a_E_pearson"].values))
    ermse_min = float(np.nanmin(df["e_from_a_E_rmse"].values))
    ermse_max = float(np.nanmax(df["e_from_a_E_rmse"].values))

    ax = fig.add_subplot(gs[0, 0])
    variant_panel(ax, "a_from_e_A_pearson", "Ablation comparison: A from E editing Pearson",
                  ylim=(amin - 0.0018, amax + 0.0014))
    add_panel_letter(ax, "A")

    ax = fig.add_subplot(gs[0, 1])
    variant_panel(ax, "e_from_a_E_pearson", "Ablation comparison: E from A expression Pearson",
                  ylim=(max(0.0, epear_min - 0.05), epear_max + 0.06))
    add_panel_letter(ax, "B")

    ax = fig.add_subplot(gs[1, 0])
    variant_panel(ax, "a_from_e_A_rmse", "Ablation comparison: A from E editing RMSE",
                  ylim=(armse_min - 0.00035, armse_max + 0.00045))
    add_panel_letter(ax, "C")

    ax = fig.add_subplot(gs[1, 1])
    variant_panel(ax, "e_from_a_E_rmse", "Ablation comparison: E from A expression RMSE",
                  ylim=(ermse_min - 0.03, ermse_max + 0.05))
    add_panel_letter(ax, "D")

    savefig_both(fig, out_prefix)


# =========================================================
# main
# =========================================================
def main():
    ap = argparse.ArgumentParser(description="Benchmark + ablation analysis for bi_xattn_v4")
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--split_dir", required=True)
    ap.add_argument("--export_npz", required=True)
    ap.add_argument("--test_meta", required=True)
    ap.add_argument("--phase_export_dir", default=None)
    ap.add_argument("--ablation_root", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pcr_components", type=int, default=64)
    ap.add_argument("--pcr_alpha", type=float, default=1.0)
    ap.add_argument("--max_feature_metrics", type=int, default=4000)
    args = ap.parse_args()

    fig_dir = os.path.join(args.out_dir, "figures")
    table_dir = os.path.join(args.out_dir, "tables")
    ensure_dir(args.out_dir)
    ensure_dir(fig_dir)
    ensure_dir(table_dir)

    print("[INFO] loading cached matrices and splits ...")
    cached = load_cached_matrices(args.cache_dir)
    split_idx = load_split_indices(args.split_dir)
    meta_full = load_full_meta(args.split_dir)

    idx_train = split_idx["train"]
    idx_test = split_idx["test"]
    meta_train = meta_full.iloc[idx_train].reset_index(drop=True).copy()
    meta_test_full = meta_full.iloc[idx_test].reset_index(drop=True).copy()

    test_meta = pd.read_csv(args.test_meta, sep="\t")
    if len(test_meta) != len(idx_test):
        raise ValueError(
            f"Test metadata has {len(test_meta)} rows, but the recorded test split has {len(idx_test)}."
        )
    for identifier in ["sample_id", "sample_name"]:
        if identifier in test_meta.columns and identifier in meta_test_full.columns:
            exported_ids = test_meta[identifier].astype(str).to_numpy()
            recorded_ids = meta_test_full[identifier].astype(str).to_numpy()
            if not np.array_equal(exported_ids, recorded_ids):
                raise ValueError(f"Test metadata order does not match idx_test.npy for {identifier}.")
    for c in ["source", "project", "sample_type", "tissue", "tumor_or_disease"]:
        if c not in test_meta.columns:
            test_meta[c] = meta_test_full[c].values if c in meta_test_full.columns else "NA"
        test_meta[c] = test_meta[c].astype(str)
    test_meta["tissue_display"] = get_tissue_display(test_meta)

    X_expr = cached["X_expr_z"]
    X_edit = cached["X_a_logit_z"]
    Y_edit = cached["Y_a_ratio"]
    Y_expr = X_expr

    X_expr_train = np.asarray(X_expr[idx_train], dtype=np.float32)
    X_expr_test = np.asarray(X_expr[idx_test], dtype=np.float32)
    X_edit_train = np.asarray(X_edit[idx_train], dtype=np.float32)
    X_edit_test = np.asarray(X_edit[idx_test], dtype=np.float32)
    Y_edit_train = np.asarray(Y_edit[idx_train], dtype=np.float32)
    Y_edit_test = np.asarray(Y_edit[idx_test], dtype=np.float32)
    A_VALID_TRAIN = np.asarray(cached["A_valid_train"][idx_train], dtype=np.float32)
    A_VALID_INPUT_TEST = np.asarray(cached["A_valid_train"][idx_test], dtype=np.float32)
    A_VALID_CACHE_TEST = np.asarray(cached["A_valid_eval"][idx_test], dtype=np.float32)
    Y_expr_train = np.asarray(Y_expr[idx_train], dtype=np.float32)
    Y_expr_test = np.asarray(Y_expr[idx_test], dtype=np.float32)

    cond_cols = ["source", "sample_type", "tissue_display", "tumor_or_disease"]
    train_oh = pd.get_dummies(meta_train[cond_cols].fillna("NA").astype(str), drop_first=False)
    test_oh = pd.get_dummies(test_meta[cond_cols].fillna("NA").astype(str), drop_first=False)
    test_oh = test_oh.reindex(columns=train_oh.columns, fill_value=0)
    cond_train = train_oh.values.astype(np.float32)
    cond_test = test_oh.values.astype(np.float32)

    print("[INFO] loading full model exported predictions ...")
    npz = np.load(args.export_npz, allow_pickle=True)
    Y_EXPR_TEST = try_get_2d(npz, ["ye_true"])
    P_EXPR_RECON = try_get_2d(npz, ["ye_pred_recon"])
    P_EXPR_EFROMA = try_get_2d(npz, ["ye_pred_e_from_a"])
    Y_A_TEST = try_get_2d(npz, ["ya_ratio_true"])
    P_A_RECON = try_get_2d(npz, ["ya_ratio_pred_recon"])
    P_A_AFROME = try_get_2d(npz, ["ya_ratio_pred_a_from_e"])
    E_RECON_MASK = try_get_2d(npz, ["e_recon_mask"])
    A_RECON_MASK = try_get_2d(npz, ["a_recon_mask"])
    A_VALID_TEST = try_get_2d(npz, ["a_valid_eval"], required=False)
    if A_VALID_TEST is None:
        A_VALID_TEST = A_VALID_CACHE_TEST

    if Y_EXPR_TEST.shape != Y_expr_test.shape or not np.allclose(Y_EXPR_TEST, Y_expr_test, equal_nan=True):
        raise ValueError("Exported expression targets do not match the recorded test split.")
    if Y_A_TEST.shape != Y_edit_test.shape or not np.allclose(Y_A_TEST, Y_edit_test, equal_nan=True):
        raise ValueError("Exported editing targets do not match the recorded test split.")
    if A_VALID_TEST.shape != A_VALID_CACHE_TEST.shape or not np.array_equal(
        A_VALID_TEST > 0, A_VALID_CACHE_TEST > 0
    ):
        raise ValueError("Exported editing validity mask does not match the recorded test split.")
    if A_RECON_MASK.shape != A_VALID_TEST.shape or np.any((A_RECON_MASK > 0) & ~(A_VALID_TEST > 0)):
        raise ValueError("The reconstruction editing mask must be a subset of valid held-out sites.")
    if "final_ckpt_phase" in npz:
        exported_phase = str(np.asarray(npz["final_ckpt_phase"]).item())
        if exported_phase != "phase4_joint_Alight":
            raise ValueError(f"Expected Phase 4 final predictions, found {exported_phase!r}.")
    if "idx_test" in npz and not np.array_equal(np.asarray(npz["idx_test"]), idx_test):
        raise ValueError("Exported test indices do not match idx_test.npy.")

    Y_A_TEST, P_A_RECON, A_RECON_MASK = align_edit_arrays(Y_A_TEST, P_A_RECON, A_RECON_MASK)
    Y_A_TEST, P_A_AFROME, A_VALID_TEST = align_edit_arrays(Y_A_TEST, P_A_AFROME, A_VALID_TEST)
    Y_EXPR_TEST, P_EXPR_RECON = align_expr_arrays(Y_EXPR_TEST, P_EXPR_RECON)
    Y_EXPR_TEST, P_EXPR_EFROMA = align_expr_arrays(Y_EXPR_TEST, P_EXPR_EFROMA)
    if E_RECON_MASK.shape != Y_EXPR_TEST.shape:
        raise ValueError("The reconstruction expression mask does not match the expression targets.")

    global_model_df = pd.DataFrame([
        {**compute_global_metrics_edit(Y_A_TEST, P_A_RECON, A_RECON_MASK), "task": "Editing", "mode": "Recon"},
        {**compute_global_metrics_edit(Y_A_TEST, P_A_AFROME, A_VALID_TEST), "task": "Editing", "mode": "A from E"},
        {**compute_global_metrics_expr(Y_EXPR_TEST, P_EXPR_RECON, E_RECON_MASK), "task": "Expression", "mode": "Recon"},
        {**compute_global_metrics_expr(Y_EXPR_TEST, P_EXPR_EFROMA), "task": "Expression", "mode": "E from A"},
    ])

    full_edit_sample = attach_meta(compute_sample_metrics_edit(Y_A_TEST, P_A_AFROME, A_VALID_TEST), test_meta, "FullModel", task="Editing")
    full_expr_sample = attach_meta(compute_sample_metrics_expr(Y_EXPR_TEST, P_EXPR_EFROMA), test_meta, "FullModel", task="Expression")
    full_edit_feature = compute_feature_metrics(Y_A_TEST, P_A_AFROME, valid=A_VALID_TEST).assign(benchmark="FullModel", task="Editing")
    full_expr_feature = compute_feature_metrics(Y_EXPR_TEST, P_EXPR_EFROMA, valid=None).assign(benchmark="FullModel", task="Expression")

    print("[INFO] fitting baselines ...")
    preds_a = {}
    preds_e = {}

    preds_a["GlobalMean"] = GlobalMeanRegressor().fit(Y_edit_train, valid=A_VALID_TRAIN).predict(len(test_meta))
    preds_e["GlobalMean"] = GlobalMeanRegressor().fit(Y_expr_train).predict(len(test_meta))

    preds_a["CondMean"] = HierarchicalConditionMeanRegressor().fit(
        meta_train, Y_edit_train, valid=A_VALID_TRAIN
    ).predict(test_meta)
    preds_e["CondMean"] = HierarchicalConditionMeanRegressor().fit(meta_train, Y_expr_train).predict(test_meta)

    pcr_a = fit_pcr_ridge(
        X_expr_train,
        Y_edit_train,
        n_components=args.pcr_components,
        alpha=args.pcr_alpha,
        valid_train=A_VALID_TRAIN,
    )
    edit_input_train = np.concatenate([X_edit_train, A_VALID_TRAIN], axis=1)
    edit_input_test = np.concatenate([X_edit_test, A_VALID_INPUT_TEST], axis=1)
    pcr_e = fit_pcr_ridge(edit_input_train, Y_expr_train, n_components=args.pcr_components, alpha=args.pcr_alpha)
    preds_a[f"PCR{args.pcr_components}"] = pcr_a.predict(X_expr_test)
    preds_e[f"PCR{args.pcr_components}"] = pcr_e.predict(edit_input_test)

    pcrc_a = fit_pcr_ridge(
        X_expr_train,
        Y_edit_train,
        n_components=args.pcr_components,
        alpha=args.pcr_alpha,
        cond_train=cond_train,
        valid_train=A_VALID_TRAIN,
    )
    pcrc_e = fit_pcr_ridge(
        edit_input_train,
        Y_expr_train,
        n_components=args.pcr_components,
        alpha=args.pcr_alpha,
        cond_train=cond_train,
    )
    preds_a[f"PCR{args.pcr_components}+Cond"] = pcrc_a.predict(X_expr_test, cond=cond_test)
    preds_e[f"PCR{args.pcr_components}+Cond"] = pcrc_e.predict(edit_input_test, cond=cond_test)

    # Require the same finite eligible observations for every model comparison.
    evaluation_audit = {
        "Editing": audit_shared_evaluation(
            Y_A_TEST, {"FullModel": P_A_AFROME, **preds_a}, A_VALID_TEST
        ),
        "Expression": audit_shared_evaluation(
            Y_EXPR_TEST, {"FullModel": P_EXPR_EFROMA, **preds_e}
        ),
    }

    g_rows = []
    sample_edit_parts = []
    sample_expr_parts = []
    feat_edit_parts = []
    feat_expr_parts = []

    for name, pred in preds_a.items():
        pred = np.asarray(pred, dtype=np.float32)
        y_aln, p_aln, v_aln = align_edit_arrays(Y_A_TEST, pred, A_VALID_TEST)
        g_rows.append({**compute_global_metrics_edit(y_aln, p_aln, v_aln), "benchmark": name, "task": "Editing"})
        sample_edit_parts.append(
            attach_meta(
                compute_sample_metrics_edit(y_aln, p_aln, v_aln),
                test_meta.iloc[:y_aln.shape[0]].reset_index(drop=True),
                name,
                task="Editing",
            )
        )
        feat_edit_parts.append(compute_feature_metrics(y_aln, p_aln, valid=v_aln).assign(benchmark=name, task="Editing"))

    for name, pred in preds_e.items():
        pred = np.asarray(pred, dtype=np.float32)
        yt, yp = align_expr_arrays(Y_EXPR_TEST, pred)
        g_rows.append({**compute_global_metrics_expr(yt, yp), "benchmark": name, "task": "Expression"})
        sample_expr_parts.append(
            attach_meta(
                compute_sample_metrics_expr(yt, yp),
                test_meta.reset_index(drop=True),
                name,
                task="Expression",
            )
        )
        feat_expr_parts.append(compute_feature_metrics(yt, yp, valid=None).assign(benchmark=name, task="Expression"))

    g_rows.append({**compute_global_metrics_edit(Y_A_TEST, P_A_AFROME, A_VALID_TEST), "benchmark": "FullModel", "task": "Editing"})
    g_rows.append({**compute_global_metrics_expr(Y_EXPR_TEST, P_EXPR_EFROMA), "benchmark": "FullModel", "task": "Expression"})

    global_bench = pd.DataFrame(g_rows)
    global_bench["n_evaluated_entries"] = global_bench["task"].map(
        {task: audit["n_evaluated_entries"] for task, audit in evaluation_audit.items()}
    )
    global_bench["target_variance_ddof0"] = global_bench["task"].map(
        {task: audit["target_variance_ddof0"] for task, audit in evaluation_audit.items()}
    )
    with open(os.path.join(table_dir, "benchmark_evaluation_audit.json"), "w", encoding="utf-8") as audit_file:
        json.dump(evaluation_audit, audit_file, indent=2, allow_nan=False)
    sample_edit_df = pd.concat(sample_edit_parts + [full_edit_sample], axis=0, ignore_index=True)
    sample_expr_df = pd.concat(sample_expr_parts + [full_expr_sample], axis=0, ignore_index=True)
    feature_edit_df = pd.concat(feat_edit_parts + [full_edit_feature], axis=0, ignore_index=True)
    feature_expr_df = pd.concat(feat_expr_parts + [full_expr_feature], axis=0, ignore_index=True)
    per_sample_combined = pd.concat([sample_edit_df, sample_expr_df], axis=0, ignore_index=True)

    global_model_df.to_csv(os.path.join(table_dir, "full_model_mode_reference.tsv"), sep="\t", index=False)
    global_model_df.to_csv(os.path.join(table_dir, "endpoint_summary.tsv"), sep="\t", index=False)

    global_bench.to_csv(os.path.join(table_dir, "benchmark_global_metrics.tsv"), sep="\t", index=False)
    global_bench.to_csv(os.path.join(table_dir, "benchmark_summary.tsv"), sep="\t", index=False)

    per_sample_combined.to_csv(os.path.join(table_dir, "per_sample_metrics.tsv"), sep="\t", index=False)
    feature_edit_df.to_csv(os.path.join(table_dir, "per_site_metrics.tsv"), sep="\t", index=False)
    feature_expr_df.to_csv(os.path.join(table_dir, "per_gene_metrics.tsv"), sep="\t", index=False)

    source_summary = summarize_source_performance(sample_edit_df, sample_expr_df)
    source_summary.to_csv(os.path.join(table_dir, "source_level_summary.tsv"), sep="\t", index=False)
    source_summary.to_csv(os.path.join(table_dir, "source_summary.tsv"), sep="\t", index=False)

    phase_export_df = load_phase_export_summary(args.phase_export_dir)
    if len(phase_export_df):
        phase_export_df.to_csv(os.path.join(table_dir, "phase_checkpoint_summary.tsv"), sep="\t", index=False)
        phase_export_df.to_csv(os.path.join(table_dir, "phase_metrics.tsv"), sep="\t", index=False)

    ablation_df = load_ablation_variant_summary(args.ablation_root)
    if len(ablation_df):
        ablation_df.to_csv(os.path.join(table_dir, "ablation_variant_summary.tsv"), sep="\t", index=False)

    full_variant_row = {
        "variant": "FullModel",
        "recon_E_pearson": compute_global_metrics_expr(Y_EXPR_TEST, P_EXPR_RECON, E_RECON_MASK)["pearson"],
        "recon_E_rmse": compute_global_metrics_expr(Y_EXPR_TEST, P_EXPR_RECON, E_RECON_MASK)["rmse"],
        "recon_A_pearson": compute_global_metrics_edit(Y_A_TEST, P_A_RECON, A_RECON_MASK)["pearson"],
        "recon_A_rmse": compute_global_metrics_edit(Y_A_TEST, P_A_RECON, A_RECON_MASK)["rmse"],
        "a_from_e_A_pearson": compute_global_metrics_edit(Y_A_TEST, P_A_AFROME, A_VALID_TEST)["pearson"],
        "a_from_e_A_rmse": compute_global_metrics_edit(Y_A_TEST, P_A_AFROME, A_VALID_TEST)["rmse"],
        "e_from_a_E_pearson": compute_global_metrics_expr(Y_EXPR_TEST, P_EXPR_EFROMA)["pearson"],
        "e_from_a_E_rmse": compute_global_metrics_expr(Y_EXPR_TEST, P_EXPR_EFROMA)["rmse"],
        "final_ckpt_phase": os.path.basename(args.export_npz).replace(".eval_cache_test.npz", ""),
    }

    print("[INFO] plotting figures ...")
    plot_mode_reference(global_model_df, os.path.join(fig_dir, "Fig00_Mode_Reference"))
    plot_benchmark_overview(global_bench, os.path.join(fig_dir, "Fig01_Benchmark_Overview"))
    plot_distribution_comparison(
        sample_edit_df, sample_expr_df, feature_edit_df, feature_expr_df,
        os.path.join(fig_dir, "Fig02_Distribution_Comparison")
    )
    plot_stratified_performance(
        sample_edit_df, sample_expr_df,
        os.path.join(fig_dir, "Fig03_Stratified_Performance"), topk=5
    )
    plot_error_patterns(
        Y_A_TEST, P_A_AFROME, Y_EXPR_TEST, P_EXPR_EFROMA, A_VALID_TEST,
        test_meta.iloc[:Y_A_TEST.shape[0]].reset_index(drop=True),
        os.path.join(fig_dir, "Fig04_Error_And_Residual_Patterns")
    )
    plot_phase_checkpoint_comparison(phase_export_df, os.path.join(fig_dir, "Fig05_Phase_Checkpoint_Comparison"))
    if len(ablation_df):
        plot_ablation_variants(ablation_df, full_variant_row, os.path.join(fig_dir, "Fig06_Ablation_Variant_Comparison"))

    print(f"[DONE] outputs saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
