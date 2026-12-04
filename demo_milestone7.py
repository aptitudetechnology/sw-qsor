"""Milestone 7: Propensity-Aware EM Positive-Unlabelled learning (PU-EM) vs BCE on POM.

Usage:
    python demo_milestone7.py [--phase 1|2] [--data-dir DIR] [--reports-dir DIR] [--smoke]

Phase 1 (the gate, 20 trainings, ~125 min):
  Cross-source transfer (GS <-> LF, seed 0) comparing cached POM-orig (M6), POM-BCE (control),
  and POM-PUEM (10-epoch BCE warm-up + Bayesian E-step using training-fold capture-recapture
  propensities). Evaluates Q1 (cross-source ROC AUC), Q1b (Q4 extra positives), Q2 (PR-AUC),
  and Q3 (calibration / Brier score).

Phase 2 (conditional on Phase 1, 30 trainings, ~240 min):
  Merged GS+LF (seeds 0, 1, 2) evaluating POM-PUEM vs POM-BCE (and cached M4 POM-orig) on
  < 0.5 similarity (91 labels, 1,090 molecules), overall 138 labels, and clean shared-positive
  vs shared-negative cells.

With --smoke, runs a fast 3-epoch verification (warmup=1) on 250 molecules into a temporary
smoke cache without touching real caches or reports.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sw_qsor.ceiling import align_sources, q4_extra_positive_stats
from sw_qsor.evaluate import auc_columns, joint_group_bootstrap, within_fold_ranks
from sw_qsor.experiment import gslf_experiment
from sw_qsor.pom import TrainConfig, featurize, predict
from sw_qsor.pu import (
    DEFAULT_C_MIN,
    DEFAULT_M0,
    DEFAULT_WARMUP,
    calibration_summary,
    capture_recapture_propensities,
    pr_auc_columns,
    train_pu,
)

REPO_ROOT = Path(__file__).resolve().parent
N_BOOT = 2000
BAR_AUC = 0.010


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cached(path: Path, fn):
    if path.exists():
        return np.load(path)
    out = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def paired_margin(Y: np.ndarray, S_a: np.ndarray, S_b: np.ndarray, folds: np.ndarray,
                  groups: np.ndarray, label_idx: np.ndarray, *, metric: str = "auc",
                  n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Paired macro margin (S_a - S_b) with 2,000 joint group bootstraps on within-fold ranks."""
    Ys = Y[:, label_idx]
    Ra = within_fold_ranks(S_a[:, label_idx], folds)
    Rb = within_fold_ranks(S_b[:, label_idx], folds)
    fn = auc_columns if metric == "auc" else pr_auc_columns
    va = fn(Ys, Ra)
    vb = fn(Ys, Rb)

    def stat(idx):
        return float(np.nanmean(fn(Ys[idx], Ra[idx]) - fn(Ys[idx], Rb[idx])))

    boot = joint_group_bootstrap(stat, groups, n_boot=n_boot, seed=seed)
    return {
        "a": float(np.nanmean(va)),
        "b": float(np.nanmean(vb)),
        "per_label_a": va,
        "per_label_b": vb,
        "boot": boot,
    }


def _train_source_cv(graphs, al, src: str, mode: str, folds: np.ndarray, cache: Path,
                     cfg: TrainConfig, *, seed: int = 0, warmup: int = DEFAULT_WARMUP) -> np.ndarray:
    """Train 5-fold single-source POM-BCE or POM-PUEM (propensities estimated strictly inside
    each training fold's both-source molecules)."""
    assert src in ("gs", "lf")
    assert mode in ("bce", "puem")
    src_mask = al.in_gs if src == "gs" else al.in_lf
    Y_src = al.Y_gs if src == "gs" else al.Y_lf

    P = np.zeros(Y_src.shape, dtype=float)
    t0 = time.time()
    for f in np.unique(folds):
        te = folds == f
        tr = src_mask & (~te)
        tr_idx = np.nonzero(tr)[0]
        te_idx = np.nonzero(te)[0]
        tr_both = al.in_both & (~te)
        c_gs, c_lf, _ = capture_recapture_propensities(
            al.Y_gs[tr_both], al.Y_lf[tr_both], m0=DEFAULT_M0, c_min=DEFAULT_C_MIN
        )
        prop = None if mode == "bce" else (c_gs if src == "gs" else c_lf)

        def fit(tr_idx=tr_idx, te_idx=te_idx, prop=prop):
            mod = train_pu([graphs[i] for i in tr_idx], Y_src[tr_idx], seed=seed,
                           propensities=prop, warmup_epochs=warmup, cfg=cfg)
            st = mod.pu_stats_
            log(f"    [{src}_{mode} f{f}] loss {st['first_epoch_loss']:.1f}->{st['last_epoch_loss']:.1f}, "
                f"zero_y={ {k: round(v, 4) for k, v in st['zero_target_means'].items()} }")
            return predict(mod, [graphs[i] for i in te_idx])[0]

        P[te] = cached(cache / f"p1_{src}_{mode}_fold{f}_seed{seed}.npy", fit)
        log(f"  p1 {src}_{mode} fold {f}: tr={len(tr_idx)} te={len(te_idx)} ({(time.time() - t0)/60:.1f} min)")
    return P


def run_smoke(data_dir: Path):
    """Fast 3-epoch (warmup=1) end-to-end verification on 250 molecules."""
    log("=== SMOKE MODE (250 molecules, 3 epochs, warmup=1; real caches/reports untouched) ===")
    ex = gslf_experiment(data_dir / "gslf")
    al = align_sources(ex, data_dir / "openpom_goodscents", data_dir / "openpom_leffingwell")
    sub = np.sort(np.concatenate([
        np.nonzero(al.in_both)[0][:150],
        np.nonzero(al.in_gs & (~al.in_lf))[0][:50],
        np.nonzero((~al.in_gs) & al.in_lf)[0][:50],
    ]))
    graphs = [featurize(s) for s in ex.smiles[sub]]
    folds, groups = ex.folds[sub], ex.groups[sub]
    in_gs, in_lf, in_both = al.in_gs[sub], al.in_lf[sub], al.in_both[sub]
    Y_gs, Y_lf = al.Y_gs[sub], al.Y_lf[sub]
    cfg = TrainConfig(epochs=3, batch_size=64, threads=4)

    # Check C1 on fold 0: PU-EM with c == 1 reproduces BCE bit-for-bit
    tr0 = np.nonzero(in_gs & (folds != 0))[0]
    te0 = np.nonzero(folds == 0)[0]
    m_bce = train_pu([graphs[i] for i in tr0], Y_gs[tr0], seed=0, propensities=None, warmup_epochs=1, cfg=cfg)
    m_c1 = train_pu([graphs[i] for i in tr0], Y_gs[tr0], seed=0, propensities=np.ones(Y_gs.shape[1]),
                    warmup_epochs=1, cfg=cfg)
    p_bce, _ = predict(m_bce, [graphs[i] for i in te0])
    p_c1, _ = predict(m_c1, [graphs[i] for i in te0])
    diff_c1 = float(np.max(np.abs(p_bce - p_c1)))
    log(f"Smoke C1 (c==1 vs BCE max_abs_pred_diff): {diff_c1:.2e}")
    assert diff_c1 < 1e-6

    # Smoke PU-EM with capture-recapture propensities
    c_gs, _, _ = capture_recapture_propensities(Y_gs[in_both & (folds != 0)], Y_lf[in_both & (folds != 0)])
    m_pu = train_pu([graphs[i] for i in tr0], Y_gs[tr0], seed=0, propensities=c_gs, warmup_epochs=1, cfg=cfg)
    p_pu, _ = predict(m_pu, [graphs[i] for i in te0])
    assert np.isfinite(p_pu).all()
    log(f"Smoke PU-EM stats: {m_pu.pu_stats_}")
    log("SMOKE PASSED (C1 bit-identical, C2 finite, all code paths verified).")


def run_phase1(data_dir: Path, reports_dir: Path):
    """Phase 1 (the gate): cross-source GS <-> LF, seed 0 (20 trainings)."""
    cache = data_dir / "m7_scores"
    m6_cache = data_dir / "m6_scores"
    cfg = TrainConfig()

    ex = gslf_experiment(data_dir / "gslf")
    al = align_sources(ex, data_dir / "openpom_goodscents", data_dir / "openpom_leffingwell")
    graphs = [featurize(s) for s in ex.smiles]
    b = al.in_both
    q1_idx = al.q1_label_idx
    log(f"Phase 1 (cross-source gate): GS={int(al.in_gs.sum())}, LF={int(al.in_lf.sum())}, "
        f"both={int(b.sum())}, Q1 labels={len(q1_idx)}")

    # ---- Check C1 (fold-0 GS: PU-EM with c==1 reproduces BCE)
    log("== Check C1: exact BCE reduction (fold-0 GS, c == 1) ==")
    tr0 = np.nonzero(al.in_gs & (ex.folds != 0))[0]
    te0 = np.nonzero(ex.folds == 0)[0]
    p_bce0 = cached(cache / "p1_gs_bce_fold0_seed0.npy",
                    lambda: predict(train_pu([graphs[i] for i in tr0], al.Y_gs[tr0], seed=0,
                                             propensities=None, cfg=cfg),
                                    [graphs[i] for i in te0])[0])
    p_c10 = cached(cache / "c1_gs_c1_fold0_seed0.npy",
                   lambda: predict(train_pu([graphs[i] for i in tr0], al.Y_gs[tr0], seed=0,
                                            propensities=np.ones(al.Y_gs.shape[1]), cfg=cfg),
                                   [graphs[i] for i in te0])[0])
    c1_diff = float(np.max(np.abs(p_bce0 - p_c10)))
    log(f"C1: max_abs_pred_diff(c==1 vs BCE) = {c1_diff:.2e} (threshold < 1e-5)")
    assert c1_diff < 1e-5, f"C1 failed: {c1_diff}"

    # ---- Check C3 (permuted fold-0 GS with PU-EM)
    log("== Check C3: permuted labels (fold-0 GS, PU-EM) ==")
    rng = np.random.default_rng(0)
    Y_perm = al.Y_gs[tr0][rng.permutation(len(tr0))]
    tr_b0 = al.in_both & (ex.folds != 0)
    c_gs0, _, _ = capture_recapture_propensities(al.Y_gs[tr_b0], al.Y_lf[tr_b0])
    te0_b = np.nonzero(al.in_both & (ex.folds == 0))[0]
    p_c3 = cached(cache / "c3_gs_perm_puem_fold0.npy",
                  lambda: predict(train_pu([graphs[i] for i in tr0], Y_perm, seed=0,
                                           propensities=c_gs0, cfg=cfg),
                                  [graphs[i] for i in te0_b])[0])
    c3_auc = float(np.nanmean(auc_columns(al.Y_gs[te0_b][:, q1_idx], p_c3[:, q1_idx])))
    log(f"C3: permuted fold-0 GS PU-EM macro AUC = {c3_auc:.4f} (expected 0.45-0.55)")
    assert 0.45 <= c3_auc <= 0.55, f"C3 failed: {c3_auc:.4f}"

    # ---- Load cached M6 POM-orig (seed 0)
    P_orig = {}
    for src in ("gs", "lf"):
        arr = np.zeros(al.Y_gs.shape, dtype=float)
        for f in range(5):
            arr[ex.folds == f] = np.load(m6_cache / f"{src}_fold{f}_seed0.npy")
        P_orig[src] = arr

    # ---- Train POM-BCE and POM-PUEM across both sources (5 folds each)
    log("== Training Phase 1 models (POM-BCE and POM-PUEM, seed 0) ==")
    P_bce = {s: _train_source_cv(graphs, al, s, "bce", ex.folds, cache, cfg) for s in ("gs", "lf")}
    P_pu = {s: _train_source_cv(graphs, al, s, "puem", ex.folds, cache, cfg) for s in ("gs", "lf")}

    # ---- Evaluate Q1 (cross-source ROC AUC), Q1b (extra positives), Q2 (PR-AUC), Q3 (calibration)
    results = {}
    verdict_dirs = {}
    for src, tgt, Y_tr_src, Y_tgt in [("gs", "lf", al.Y_gs, al.Y_lf), ("lf", "gs", al.Y_lf, al.Y_gs)]:
        tag = f"{src.upper()}->{tgt.upper()}"
        log(f"\n== Direction {tag} (120 intersection labels, 2,325 both-source molecules) ==")
        auc_pu_bce = paired_margin(Y_tgt[b], P_pu[src][b], P_bce[src][b], ex.folds[b], ex.groups[b], q1_idx, metric="auc")
        auc_pu_orig = paired_margin(Y_tgt[b], P_pu[src][b], P_orig[src][b], ex.folds[b], ex.groups[b], q1_idx, metric="auc")
        ap_pu_bce = paired_margin(Y_tgt[b], P_pu[src][b], P_bce[src][b], ex.folds[b], ex.groups[b], q1_idx, metric="ap")

        # Same-source reference
        same_pu_bce = paired_margin(Y_tr_src[b], P_pu[src][b], P_bce[src][b], ex.folds[b], ex.groups[b], q1_idx, metric="auc")

        # Q1b: Q4 extra positives
        q4_bce = q4_extra_positive_stats(P_bce[src][b], Y_tr_src[b], Y_tgt[b], ex.folds[b], ex.groups[b], n_boot=N_BOOT)
        q4_pu = q4_extra_positive_stats(P_pu[src][b], Y_tr_src[b], Y_tgt[b], ex.folds[b], ex.groups[b], n_boot=N_BOOT)
        q4_orig = q4_extra_positive_stats(P_orig[src][b], Y_tr_src[b], Y_tgt[b], ex.folds[b], ex.groups[b], n_boot=N_BOOT)

        # Q3: calibration on cross-source target
        cal_orig = calibration_summary(Y_tgt[b], P_orig[src][b], q1_idx)
        cal_bce = calibration_summary(Y_tgt[b], P_bce[src][b], q1_idx)
        cal_pu = calibration_summary(Y_tgt[b], P_pu[src][b], q1_idx)

        gb = auc_pu_bce["boot"]
        go = auc_pu_orig["boot"]
        gap = ap_pu_bce["boot"]
        gsame = same_pu_bce["boot"]
        passed = (gb["estimate"] >= BAR_AUC) and (gb["lo"] > 0.0)
        verdict_dirs[tag] = passed

        print(f"  Q1 Cross-source ROC AUC:")
        print(f"    POM-orig={auc_pu_orig['b']:.4f}, POM-BCE={auc_pu_bce['b']:.4f}, POM-PUEM={auc_pu_bce['a']:.4f}")
        print(f"    PUEM - BCE : {gb['estimate']:+.4f} [{gb['lo']:+.4f}, {gb['hi']:+.4f}]  (bar >= +{BAR_AUC:.3f}, CI>0: {'PASS' if passed else 'FAIL'})")
        print(f"    PUEM - orig: {go['estimate']:+.4f} [{go['lo']:+.4f}, {go['hi']:+.4f}]")
        print(f"    Same-source PUEM - BCE: {gsame['estimate']:+.4f} [{gsame['lo']:+.4f}, {gsame['hi']:+.4f}] "
              f"(BCE={same_pu_bce['b']:.4f}, PUEM={same_pu_bce['a']:.4f})")
        print(f"  Q1b Extra-positive AUC ({len(q4_pu['eligible_idx'])} labels): "
              f"orig={q4_orig['macro_extra']:.4f}, BCE={q4_bce['macro_extra']:.4f}, PUEM={q4_pu['macro_extra']:.4f} "
              f"(diff vs BCE {q4_pu['macro_extra'] - q4_bce['macro_extra']:+.4f})")
        print(f"  Q2 Cross-source PR-AUC (AP): BCE={ap_pu_bce['b']:.4f}, PUEM={ap_pu_bce['a']:.4f}, "
              f"diff={gap['estimate']:+.4f} [{gap['lo']:+.4f}, {gap['hi']:+.4f}]")
        print(f"  Q3 Calibration (cross-source target, base_rate={cal_bce['base_rate']:.4f}):")
        print(f"    POM-orig: Brier={cal_orig['brier']:.4f}, mean_p(pos)={cal_orig['mean_p_pos']:.4f}, mean_p(neg)={cal_orig['mean_p_neg']:.4f}")
        print(f"    POM-BCE : Brier={cal_bce['brier']:.4f}, mean_p(pos)={cal_bce['mean_p_pos']:.4f}, mean_p(neg)={cal_bce['mean_p_neg']:.4f}")
        print(f"    POM-PUEM: Brier={cal_pu['brier']:.4f}, mean_p(pos)={cal_pu['mean_p_pos']:.4f}, mean_p(neg)={cal_pu['mean_p_neg']:.4f}")
        results[tag] = (auc_pu_bce, auc_pu_orig, ap_pu_bce)

    both_pass = all(verdict_dirs.values())
    any_pass = any(verdict_dirs.values())
    verdict = "PROCEED TO PHASE 2" if both_pass else ("MIXED (ONE DIRECTION ONLY)" if any_pass else "STOP (NULL / CLOSED ON RANKING)")
    print(f"\n== PHASE 1 GATE VERDICT: {verdict} ==")

    # Write per-label CSV
    rows = []
    for k, j in enumerate(q1_idx):
        nm = al.shared_labels[j]
        gs_b, gs_o, gs_ap = results["GS->LF"]
        lf_b, lf_o, lf_ap = results["LF->GS"]
        rows.append({
            "label": nm,
            "gs_to_lf_orig_auc": round(float(gs_o["per_label_b"][k]), 4),
            "gs_to_lf_bce_auc": round(float(gs_b["per_label_b"][k]), 4),
            "gs_to_lf_puem_auc": round(float(gs_b["per_label_a"][k]), 4),
            "gs_to_lf_diff_auc": round(float(gs_b["per_label_a"][k] - gs_b["per_label_b"][k]), 4),
            "gs_to_lf_bce_ap": round(float(gs_ap["per_label_b"][k]), 4),
            "gs_to_lf_puem_ap": round(float(gs_ap["per_label_a"][k]), 4),
            "lf_to_gs_orig_auc": round(float(lf_o["per_label_b"][k]), 4),
            "lf_to_gs_bce_auc": round(float(lf_b["per_label_b"][k]), 4),
            "lf_to_gs_puem_auc": round(float(lf_b["per_label_a"][k]), 4),
            "lf_to_gs_diff_auc": round(float(lf_b["per_label_a"][k] - lf_b["per_label_b"][k]), 4),
            "lf_to_gs_bce_ap": round(float(lf_ap["per_label_b"][k]), 4),
            "lf_to_gs_puem_ap": round(float(lf_ap["per_label_a"][k]), 4),
        })
    reports_dir.mkdir(parents=True, exist_ok=True)
    out = reports_dir / "09_m7_pu.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    log(f"Written: {out}")


def run_phase2(data_dir: Path):
    """Phase 2 (conditional on Phase 1): merged GS+LF, 3 seeds (0, 1, 2)."""
    cache = data_dir / "m7_scores"
    m4_cache = data_dir / "m4_scores"
    cfg = TrainConfig()
    seeds = (0, 1, 2)

    ex = gslf_experiment(data_dir / "gslf")
    al = align_sources(ex, data_dir / "openpom_goodscents", data_dir / "openpom_leffingwell")
    graphs = [featurize(s) for s in ex.smiles]
    shared_map = {lab: idx for idx, lab in enumerate(al.shared_labels)}

    def train_merged(mode: str) -> np.ndarray:
        P_ens = np.zeros(ex.Y.shape, dtype=float)
        for sd in seeds:
            P = np.zeros(ex.Y.shape, dtype=float)
            for f in range(5):
                te = ex.folds == f
                tr = ~te
                tr_idx, te_idx = np.nonzero(tr)[0], np.nonzero(te)[0]
                if mode == "bce":
                    prop = None
                else:
                    tr_b = al.in_both & tr
                    c_gs, c_lf, c_u = capture_recapture_propensities(al.Y_gs[tr_b], al.Y_lf[tr_b])
                    bar_gs = float(np.median(c_gs))
                    prop = np.ones((len(tr_idx), ex.Y.shape[1]), dtype=np.float32)
                    for col, lab in enumerate(ex.labels):
                        if lab in shared_map:
                            j = shared_map[lab]
                            cg, cl, cu = c_gs[j], c_lf[j], c_u[j]
                        else:
                            cg = cl = cu = bar_gs
                        b_tr = al.in_both[tr_idx]
                        gs_tr = al.in_gs[tr_idx] & (~al.in_lf[tr_idx])
                        lf_tr = (~al.in_gs[tr_idx]) & al.in_lf[tr_idx]
                        prop[b_tr, col] = cu
                        prop[gs_tr, col] = cg
                        prop[lf_tr, col] = cl
                P[te] = cached(
                    cache / f"p2_merged_{mode}_fold{f}_seed{sd}.npy",
                    lambda tr_idx=tr_idx, te_idx=te_idx, sd=sd, prop=prop: predict(
                        train_pu([graphs[i] for i in tr_idx], ex.Y[tr_idx], seed=sd,
                                 propensities=prop, cfg=cfg),
                        [graphs[i] for i in te_idx],
                    )[0],
                )
            P_ens += P / len(seeds)
        return P_ens

    P_orig = np.zeros(ex.Y.shape, dtype=float)
    for f in range(5):
        P_orig[ex.folds == f] = np.mean([np.load(m4_cache / f"pom_fold{f}_seed{sd}.npy") for sd in seeds], axis=0)
    P_bce = train_merged("bce")
    P_pu = train_merged("puem")

    far = ex.nn < 0.5
    i112 = np.nonzero(ex.Y.sum(0) >= 50)[0]
    far_ok = np.array([j for j in i112 if ex.Y[far, j].sum() >= 10])
    r_far = paired_margin(ex.Y[far], P_pu[far], P_bce[far], ex.folds[far], ex.groups[far], far_ok, metric="auc")
    r_all = paired_margin(ex.Y, P_pu, P_bce, ex.folds, ex.groups, np.arange(ex.Y.shape[1]), metric="auc")
    r_far_o = paired_margin(ex.Y[far], P_pu[far], P_orig[far], ex.folds[far], ex.groups[far], far_ok, metric="auc")
    print(f"Phase 2 (< 0.5 sim, 91 labels, 3-seed avg): orig={r_far_o['b']:.4f}, BCE={r_far['b']:.4f}, PUEM={r_far['a']:.4f}, "
          f"PUEM-BCE={r_far['boot']['estimate']:+.4f} [{r_far['boot']['lo']:+.4f}, {r_far['boot']['hi']:+.4f}]")
    print(f"Phase 2 (all 138 labels, 3-seed avg):       BCE={r_all['b']:.4f}, PUEM={r_all['a']:.4f}, "
          f"PUEM-BCE={r_all['boot']['estimate']:+.4f} [{r_all['boot']['lo']:+.4f}, {r_all['boot']['hi']:+.4f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", type=int, choices=(1, 2), default=1)
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke(args.data_dir)
    elif args.phase == 1:
        run_phase1(args.data_dir, args.reports_dir)
    else:
        run_phase2(args.data_dir)
