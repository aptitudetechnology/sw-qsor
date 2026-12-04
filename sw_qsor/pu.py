"""Milestone 7: Propensity-Aware EM Positive-Unlabelled learning (PU-EM) for POM.

Implements ``plan-milestone-7.md``:
  - Empirical-Bayes capture-recapture propensities computed strictly inside each training fold
    from GoodScents/Leffingwell overlap (m0 = 10, floor c_min = 0.20).
  - Exact stop-gradient Bayesian E-step soft targets on unlabelled zeros (reduces bit-for-bit
    to standard BCEWithLogitsLoss when c == 1).
  - Deterministic CPU training mirroring ``sw_qsor.pom.train`` with identical architecture,
    optimiser, scheduler, batching, regularisation, and OpenPOM label weights.
  - Secondary evaluation metrics: per-column PR-AUC (Average Precision) and calibration stats.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from sw_qsor.pom import (
    POM,
    Graph,
    TrainConfig,
    _batches,
    collate,
    imbalance_weights,
    regularization,
)

DEFAULT_M0 = 10.0
DEFAULT_C_MIN = 0.20
DEFAULT_WARMUP = 10


def capture_recapture_propensities(
    Y_gs_both: np.ndarray,
    Y_lf_both: np.ndarray,
    *,
    m0: float = DEFAULT_M0,
    c_min: float = DEFAULT_C_MIN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Empirical-Bayes capture-recapture observation propensities on training-fold both-source
    molecules.

    Returns ``(c_gs, c_lf, c_union)``, each shape ``(n_labels,)`` in ``[c_min, 1.0]``:
      - ``c_gs[t]  ≈ P(GS=1 | LF=1)`` shrunk toward pooled GS recall with prior strength ``m0``
      - ``c_lf[t]  ≈ P(LF=1 | GS=1)`` shrunk toward pooled LF recall with prior strength ``m0``
      - ``c_union  = 1 - (1 - c_gs) * (1 - c_lf)`` (implied recall on merged both-source rows).
    """
    Yg = np.asarray(Y_gs_both, dtype=np.float64)
    Yl = np.asarray(Y_lf_both, dtype=np.float64)
    n_gs = Yg.sum(0)
    n_lf = Yl.sum(0)
    n_sh = (Yg * Yl).sum(0)

    bar_gs = float(n_sh.sum() / max(n_lf.sum(), 1.0))
    bar_lf = float(n_sh.sum() / max(n_gs.sum(), 1.0))

    c_gs = np.clip((n_sh + m0 * bar_gs) / (n_lf + m0), c_min, 1.0)
    c_lf = np.clip((n_sh + m0 * bar_lf) / (n_gs + m0), c_min, 1.0)
    c_union = 1.0 - (1.0 - c_gs) * (1.0 - c_lf)
    return c_gs.astype(np.float32), c_lf.astype(np.float32), c_union.astype(np.float32)


def pu_em_targets(logits: torch.Tensor, y_obs: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Stop-gradient Bayesian E-step posterior targets ``P(Y*=1 | S, x)``.

    For ``y_obs == 1`` returns ``1.0``.
    For ``y_obs == 0`` returns ``((1 - c) * p) / (1 - c * p)`` where ``p = sigmoid(logits)``.
    When ``c == 1.0`` everywhere, returns ``y_obs`` bit-for-bit.
    """
    with torch.no_grad():
        p = torch.sigmoid(logits)
        denom = torch.clamp(1.0 - c * p, min=1e-6)
        post = torch.clamp(((1.0 - c) * p) / denom, 0.0, 1.0)
        return torch.where(y_obs > 0.5, torch.ones_like(y_obs), post)


def weighted_bce_loss(logits: torch.Tensor, targets: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Standard BCEWithLogitsLoss with OpenPOM's per-label weights (sum over labels, mean over batch)."""
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (ce * w).sum(1).mean()


def train_pu(
    graphs: list[Graph],
    Y: np.ndarray,
    seed: int,
    *,
    propensities: np.ndarray | None = None,
    warmup_epochs: int = DEFAULT_WARMUP,
    cfg: TrainConfig = TrainConfig(),
    log=None,
) -> POM:
    """Train POM with standard weighted BCE (``propensities=None``) or PU-EM.

    ``propensities`` may be ``None`` (standard BCE), shape ``(n_tasks,)`` (per-label), or
    shape ``(n_samples, n_tasks)`` (per-molecule, per-label for merged GS+LF).
    Attaches ``model.pu_stats_`` with loss trajectory and E-step soft-target diagnostics (C2).
    """
    torch.set_num_threads(cfg.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = POM(n_tasks=Y.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8)
    sched = torch.optim.lr_scheduler.StepLR(opt, cfg.decay_steps, cfg.decay_rate)
    w = imbalance_weights(Y)
    Yt = torch.from_numpy(np.asarray(Y, dtype=np.float32))

    ct = None
    per_sample_c = False
    if propensities is not None:
        arr = np.asarray(propensities, dtype=np.float32)
        if arr.ndim == 1:
            ct = torch.from_numpy(arr)[None, :]  # (1, n_tasks)
        elif arr.ndim == 2:
            ct = torch.from_numpy(arr)  # (n_samples, n_tasks)
            per_sample_c = True
        else:
            raise ValueError(f"propensities must be 1-D or 2-D, got shape {arr.shape}")

    model.train()
    epoch_losses: list[float] = []
    zero_target_means: dict[int, float] = {}
    has_nonfinite = False

    for epoch in range(cfg.epochs):
        tot = 0.0
        zero_sum = 0.0
        zero_cnt = 0
        use_em = (ct is not None) and (epoch >= warmup_epochs)
        for idx in _batches(len(graphs), cfg.batch_size, rng):
            b = collate([graphs[i] for i in idx])
            opt.zero_grad()
            logits, _ = model(b)
            yb = Yt[idx]
            if use_em:
                cb = ct[idx] if per_sample_c else ct
                targets = pu_em_targets(logits, yb, cb)
                with torch.no_grad():
                    zmask = yb <= 0.5
                    zero_sum += float(targets[zmask].sum().item())
                    zero_cnt += int(zmask.sum().item())
            else:
                targets = yb
            loss = weighted_bce_loss(logits, targets, w) + regularization(model, cfg.weight_decay)
            if not torch.isfinite(loss):
                has_nonfinite = True
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}")
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.item())
        epoch_losses.append(tot)
        if use_em and zero_cnt > 0 and (epoch == warmup_epochs or epoch == cfg.epochs - 1):
            zero_target_means[epoch + 1] = zero_sum / zero_cnt
        if log:
            log(epoch + 1, tot)

    model.pu_stats_ = {
        "has_nonfinite": has_nonfinite,
        "first_epoch_loss": epoch_losses[0] if epoch_losses else float("nan"),
        "last_epoch_loss": epoch_losses[-1] if epoch_losses else float("nan"),
        "zero_target_means": zero_target_means,
    }
    return model


def pr_auc_columns(Y: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Per-column Average Precision (PR-AUC); NaN for columns without both classes."""
    Y = np.asarray(Y).astype(bool)
    S = np.asarray(S, dtype=float)
    out = np.full(Y.shape[1], np.nan)
    for j in range(Y.shape[1]):
        n1 = int(Y[:, j].sum())
        if 0 < n1 < len(Y):
            out[j] = float(average_precision_score(Y[:, j], S[:, j]))
    return out


def calibration_summary(Y: np.ndarray, P: np.ndarray, label_idx: np.ndarray) -> dict:
    """Brier score and mean predicted probabilities on positives and negatives over ``label_idx``."""
    Ys = np.asarray(Y)[:, label_idx].astype(bool)
    Ps = np.asarray(P, dtype=float)[:, label_idx]
    brier = float(np.mean((Ps - Ys.astype(float)) ** 2))
    pos_mean = float(Ps[Ys].mean()) if Ys.any() else float("nan")
    neg_mean = float(Ps[~Ys].mean()) if (~Ys).any() else float("nan")
    return {
        "brier": brier,
        "mean_p_pos": pos_mean,
        "mean_p_neg": neg_mean,
        "base_rate": float(Ys.mean()),
    }
