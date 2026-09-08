"""Deterministic evaluation inputs for the three manuscript tasks."""

from __future__ import annotations

import numpy as np
try:
    import torch
except ImportError:  # permits pure NumPy mask audits in lightweight environments
    torch = None

from config_bi_xattn_v4 import RECON_EVAL_MASK_A, RECON_EVAL_MASK_E, RECON_EVAL_SEED


def deterministic_reconstruction_masks_numpy(
    n_rows: int,
    n_expr: int,
    valid: np.ndarray,
    row_offset: int,
    seed: int = RECON_EVAL_SEED,
    expression_rate: float = RECON_EVAL_MASK_E,
    editing_rate: float = RECON_EVAL_MASK_A,
):
    """Pure NumPy implementation used by the runtime wrapper and audits."""
    valid = np.asarray(valid) > 0
    if valid.ndim != 2 or valid.shape[0] != n_rows:
        raise ValueError("valid must be two-dimensional with n_rows rows.")
    if not (0.0 <= expression_rate <= 1.0 and 0.0 <= editing_rate <= 1.0):
        raise ValueError("Masking rates must lie in [0, 1].")

    n_site = valid.shape[1]
    e_mask = np.zeros((n_rows, n_expr), dtype=np.float32)
    a_mask = np.zeros((n_rows, n_site), dtype=np.float32)
    for local_row in range(n_rows):
        global_row = int(row_offset) + local_row
        rng_e = np.random.default_rng(np.random.SeedSequence([int(seed), global_row, 0]))
        rng_a = np.random.default_rng(np.random.SeedSequence([int(seed), global_row, 1]))
        e_mask[local_row] = (rng_e.random(n_expr) < expression_rate).astype(np.float32)
        a_mask[local_row] = (
            (rng_a.random(n_site) < editing_rate) & valid[local_row]
        ).astype(np.float32)
    return e_mask, a_mask


def deterministic_reconstruction_masks(
    xe: "torch.Tensor",
    a_valid: "torch.Tensor",
    row_offset: int,
    seed: int = RECON_EVAL_SEED,
    expression_rate: float = RECON_EVAL_MASK_E,
    editing_rate: float = RECON_EVAL_MASK_A,
):
    """Return reproducible expression/editing masks for a contiguous sample batch.

    A separate random stream is derived from the global sample position and
    modality. Editing entries can be masked only when they meet the held-out
    evaluation coverage criterion encoded by ``a_valid``.
    """
    if torch is None:
        raise ImportError("PyTorch is required for tensor reconstruction masks.")
    if xe.ndim != 2 or a_valid.ndim != 2 or xe.shape[0] != a_valid.shape[0]:
        raise ValueError("xe and a_valid must be two-dimensional with equal row counts.")
    n_rows, n_expr = xe.shape
    valid_cpu = a_valid.detach().cpu().numpy() > 0
    e_mask, a_mask = deterministic_reconstruction_masks_numpy(
        n_rows=n_rows,
        n_expr=n_expr,
        valid=valid_cpu,
        row_offset=row_offset,
        seed=seed,
        expression_rate=expression_rate,
        editing_rate=editing_rate,
    )

    return (
        torch.from_numpy(e_mask).to(device=xe.device, dtype=xe.dtype),
        torch.from_numpy(a_mask).to(device=a_valid.device, dtype=xe.dtype),
    )


def build_evaluation_inputs(xe, xa, a_valid, mode, row_offset):
    """Build model inputs, model mask tokens, and metric masks for one task."""
    if mode == "recon":
        mE, mA = deterministic_reconstruction_masks(xe, a_valid, row_offset=row_offset)
        return xe * (1.0 - mE), xa * (1.0 - mA), mE, mA, mE, mA
    if mode == "a_from_e":
        mE = torch.zeros_like(xe)
        mA = a_valid.float()
        return xe, torch.zeros_like(xa), mE, mA, torch.ones_like(xe), mA
    if mode == "e_from_a":
        mE = torch.ones_like(xe)
        mA = torch.zeros_like(xa)
        return torch.zeros_like(xe), xa, mE, mA, mE, a_valid.float()
    raise ValueError(f"Unknown evaluation mode: {mode}")
