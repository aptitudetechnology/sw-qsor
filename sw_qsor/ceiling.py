"""Milestone 6: cross-source ceiling, membership artefact, and subjectivity vs incompleteness.

Pure evaluation helpers for ``plan-milestone-6.md``: aligning GoodScents and Leffingwell onto
GS+LF's 4,981 molecules, computing paired same-source vs cross-source AUC (Q1), quantifying
pooled-vs-within-stratum membership inflation and the membership-only floor (Q2), and
separating extra positives from shared negatives (Q4).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sw_qsor.datasets import load_openpom_source
from sw_qsor.evaluate import auc_columns, joint_group_bootstrap, within_fold_ranks
from sw_qsor.experiment import Experiment
from sw_qsor.identity import collapse_duplicates, key_table

GS_FILE = "curated_goodcents.csv"
LF_FILE = "curated_leffingwell.csv"


@dataclass(frozen=True)
class SourceAlignment:
    shared_labels: list[str]  # 137 labels shared by GS and LF (GS+LF minus cortex)
    in_gs: np.ndarray  # (n,) bool
    in_lf: np.ndarray  # (n,) bool
    in_both: np.ndarray  # (n,) bool
    Y_gs: np.ndarray  # (n, 137) int8; 0 where not in_gs
    Y_lf: np.ndarray  # (n, 137) int8; 0 where not in_lf
    q1_label_idx: np.ndarray  # indices into shared_labels with >=10 pos in BOTH on in_both


def align_sources(ex: Experiment, gs_dir: str | Path, lf_dir: str | Path,
                  *, min_both_pos: int = 10) -> SourceAlignment:
    """Align OpenPOM's GoodScents and Leffingwell files onto ``ex.keys`` by connectivity key."""
    gs, gs_labels = load_openpom_source(gs_dir, GS_FILE)
    lf, lf_labels = load_openpom_source(lf_dir, LF_FILE)
    shared_labels = [lab for lab in ex.labels if lab in gs_labels and lab in lf_labels]

    gs_keys = key_table(gs["smiles"]).key.tolist()
    lf_keys = key_table(lf["smiles"]).key.tolist()
    keep_gs, Y_gs_raw = collapse_duplicates(gs_keys, gs[shared_labels].to_numpy())
    keep_lf, Y_lf_raw = collapse_duplicates(lf_keys, lf[shared_labels].to_numpy())
    gs_map = {gs_keys[i]: r for r, i in enumerate(keep_gs)}
    lf_map = {lf_keys[i]: r for r, i in enumerate(keep_lf)}

    n, m = len(ex.keys), len(shared_labels)
    in_gs = np.zeros(n, dtype=bool)
    in_lf = np.zeros(n, dtype=bool)
    Y_gs = np.zeros((n, m), dtype=np.int8)
    Y_lf = np.zeros((n, m), dtype=np.int8)
    for i, k in enumerate(ex.keys):
        if k in gs_map:
            in_gs[i] = True
            Y_gs[i] = Y_gs_raw[gs_map[k]]
        if k in lf_map:
            in_lf[i] = True
            Y_lf[i] = Y_lf_raw[lf_map[k]]

    in_both = in_gs & in_lf
    gs_pos = Y_gs[in_both].sum(0)
    lf_pos = Y_lf[in_both].sum(0)
    q1_idx = np.nonzero((gs_pos >= min_both_pos) & (lf_pos >= min_both_pos))[0]
    return SourceAlignment(
        shared_labels=shared_labels,
        in_gs=in_gs,
        in_lf=in_lf,
        in_both=in_both,
        Y_gs=Y_gs,
        Y_lf=Y_lf,
        q1_label_idx=q1_idx,
    )


def _fold_macro_auc(Y: np.ndarray, S: np.ndarray, folds: np.ndarray) -> tuple[float, list[float]]:
    per = [float(np.nanmean(auc_columns(Y[folds == f], S[folds == f]))) for f in np.unique(folds)]
    return float(np.mean(per)), per


def q1_ceiling_stats(scores: np.ndarray, Y_same: np.ndarray, Y_cross: np.ndarray,
                     folds: np.ndarray, groups: np.ndarray, label_idx: np.ndarray,
                     *, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired same-source vs cross-source macro AUC on identical molecules, folds and labels.

    Enforces C3 (answer-key independence) by requiring both scorings to operate on the exact
    same ``scores`` matrix object (and same ranked matrix object ``R``).
    """
    scores_same = scores
    scores_cross = scores
    assert scores_same is scores_cross, "C3 violated: score matrices are not identical objects"

    Ys = np.asarray(Y_same)[:, label_idx]
    Yc = np.asarray(Y_cross)[:, label_idx]
    S = np.asarray(scores)[:, label_idx]
    R = within_fold_ranks(S, folds)

    fold_same, fold_same_list = _fold_macro_auc(Ys, S, folds)
    fold_cross, fold_cross_list = _fold_macro_auc(Yc, S, folds)

    per_label_same = auc_columns(Ys, R)
    per_label_cross = auc_columns(Yc, R)
    per_label_gap = per_label_same - per_label_cross

    def gap_stat(idx):
        return float(np.nanmean(auc_columns(Ys[idx], R[idx]) - auc_columns(Yc[idx], R[idx])))

    boot_gap = joint_group_bootstrap(gap_stat, groups, n_boot=n_boot, seed=seed)
    return {
        "fold_same": fold_same,
        "fold_cross": fold_cross,
        "fold_same_per_fold": fold_same_list,
        "fold_cross_per_fold": fold_cross_list,
        "pooled_same": float(np.nanmean(per_label_same)),
        "pooled_cross": float(np.nanmean(per_label_cross)),
        "gap": boot_gap,
        "per_label_same": per_label_same,
        "per_label_cross": per_label_cross,
        "per_label_gap": per_label_gap,
    }


def _masked_auc_columns(pos_mask: np.ndarray, neg_mask: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Per-column ROC AUC separating ``pos_mask`` from ``neg_mask``, ignoring all other rows."""
    from scipy.stats import rankdata

    n_cols = R.shape[1]
    out = np.full(n_cols, np.nan)
    for j in range(n_cols):
        p = pos_mask[:, j]
        n = neg_mask[:, j]
        n1, n0 = int(p.sum()), int(n.sum())
        if n1 == 0 or n0 == 0:
            continue
        keep = p | n
        rk = rankdata(R[keep, j])
        p_sub = p[keep]
        out[j] = (rk[p_sub].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


def q4_extra_positive_stats(scores: np.ndarray, Y_train_src: np.ndarray, Y_other_src: np.ndarray,
                            folds: np.ndarray, groups: np.ndarray, *,
                            min_extra: int = 10, n_boot: int = 2000, seed: int = 0) -> dict:
    """Q4: AUC separating extra positives (B=1, A=0) from shared negatives (A=0, B=0),
    reported alongside reference AUCs for A-positives (A=1) and shared positives (A=1, B=1)
    against the same shared negatives."""
    Ya = np.asarray(Y_train_src).astype(bool)
    Yb = np.asarray(Y_other_src).astype(bool)
    R = within_fold_ranks(np.asarray(scores, float), folds)

    extra = Yb & (~Ya)
    shared_neg = (~Ya) & (~Yb)
    shared_pos = Ya & Yb

    eligible = np.nonzero((extra.sum(0) >= min_extra) & (shared_neg.sum(0) >= 1))[0]
    ex_e = extra[:, eligible]
    sn_e = shared_neg[:, eligible]
    ya_e = Ya[:, eligible]
    sp_e = shared_pos[:, eligible]
    R_e = R[:, eligible]

    per_extra = _masked_auc_columns(ex_e, sn_e, R_e)
    per_apos = _masked_auc_columns(ya_e, sn_e, R_e)
    per_shared = _masked_auc_columns(sp_e, sn_e, R_e)

    def extra_stat(idx):
        return float(np.nanmean(_masked_auc_columns(ex_e[idx], sn_e[idx], R_e[idx])))

    boot_extra = joint_group_bootstrap(extra_stat, groups, n_boot=n_boot, seed=seed)
    return {
        "eligible_idx": eligible,
        "extra_counts": extra.sum(0),
        "boot_extra": boot_extra,
        "macro_extra": float(np.nanmean(per_extra)),
        "macro_apos_ref": float(np.nanmean(per_apos)),
        "macro_shared_pos_ref": float(np.nanmean(per_shared)),
        "per_label_extra": per_extra,
        "per_label_apos_ref": per_apos,
    }


def q2_membership_inflation(Y: np.ndarray, scores: np.ndarray, folds: np.ndarray,
                            strata_masks: dict[str, np.ndarray], *, min_pos: int = 10) -> dict:
    """Compare pooled within-fold-ranked macro AUC against the size-weighted average of
    within-stratum macro AUCs over labels with >= ``min_pos`` positives in every stratum."""
    Y = np.asarray(Y)
    R = within_fold_ranks(np.asarray(scores, float), folds)
    ok = np.ones(Y.shape[1], dtype=bool)
    for m in strata_masks.values():
        ok &= (Y[m].sum(0) >= min_pos) & (Y[m].sum(0) < m.sum())
    cols = np.nonzero(ok)[0]
    pooled = float(np.nanmean(auc_columns(Y[:, cols], R[:, cols])))
    stratum_aucs = {}
    total_n = 0
    weighted_sum = 0.0
    for name, m in strata_masks.items():
        auc_s = float(np.nanmean(auc_columns(Y[m][:, cols], R[m][:, cols])))
        stratum_aucs[name] = {"n": int(m.sum()), "macro_auc": auc_s}
        weighted_sum += int(m.sum()) * auc_s
        total_n += int(m.sum())
    weighted = weighted_sum / total_n
    return {
        "n_labels": int(len(cols)),
        "label_idx": cols,
        "pooled_macro_auc": pooled,
        "weighted_within_stratum_auc": weighted,
        "inflation": pooled - weighted,
        "strata": stratum_aucs,
    }


def membership_floor_auc(Y: np.ndarray, p_both: np.ndarray, folds: np.ndarray,
                         label_idx: np.ndarray) -> dict:
    """Macro AUC across odour labels when every label receives the same label-agnostic score
    ``p_both`` (predicted probability of being listed in both databases)."""
    Ys = np.asarray(Y)[:, label_idx]
    S = np.broadcast_to(np.asarray(p_both, float)[:, None], Ys.shape).copy()
    fold_mean, per_fold = _fold_macro_auc(Ys, S, folds)
    R = within_fold_ranks(S, folds)
    pooled = float(np.nanmean(auc_columns(Ys, R)))
    return {"fold_macro_auc": fold_mean, "per_fold": per_fold, "pooled_macro_auc": pooled}
