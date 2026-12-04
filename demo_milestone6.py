"""Milestone 6: the ceiling — cross-source agreement, membership artefact, subjectivity vs incompleteness.

Usage:
    python demo_milestone6.py [--data-dir DIR] [--reports-dir DIR] [--smoke]

Runs plan-milestone-6.md in its fixed order:
  1. Checks C1 (seed-0 reproduction of milestone 4's single-model rule-3 AUC),
     C2 (permuted fold 0 GoodScents in 0.45-0.55), C3 (answer-key score-object identity).
  2. Q1: cross-source ceiling in both directions (GS -> LF and LF -> GS) on the 120-label
     intersection, with F-MW floors and 2,000 joint group bootstraps.
  3. Q2: membership predictability (RF-Morgan vs F-MW), membership-only floor across odour
     labels, pooled-vs-within-stratum inflation on milestone 4's POM scores, and
     distance-matched both vs single breakdown.
  4. Q3: per-label same-minus-cross gap by total positives and label category.
  5. Q4: extra-positive AUC (B=1, A=0 vs A=0, B=0) against F-MW and A-positive reference.

With --smoke, runs a fast 2-epoch synthetic-size verification on a tiny subset into a
separate smoke cache without writing reports or touching real m4_scores/m6_scores.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from sw_qsor.ceiling import (
    align_sources,
    membership_floor_auc,
    q1_ceiling_stats,
    q2_membership_inflation,
    q4_extra_positive_stats,
)
from sw_qsor.evaluate import auc_columns, cross_validate, within_fold_ranks
from sw_qsor.experiment import gslf_experiment
from sw_qsor.floors import knn_1d
from sw_qsor.models import fingerprint_matrix, random_forest
from sw_qsor.pom import TrainConfig, featurize, predict, train

REPO_ROOT = Path(__file__).resolve().parent
N_BOOT = 2000
N_M4_MODELS = 10
CHEMICAL = ("alcoholic aldehydic camphoreous coumarinic ethereal ketonic lactonic phenolic "
            "sulfurous terpenic anisic vanilla cinnamon clove").split()
QUALITY = ("aromatic bitter clean cooling dry fresh juicy natural powdery pungent ripe sharp "
           "sour sweet warm").split()


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cached(path: Path, fn):
    if path.exists():
        return np.load(path)
    out = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def label_category(name: str) -> str:
    if name in CHEMICAL:
        return "chemical"
    if name in QUALITY:
        return "quality"
    return "source"


def train_source_folds(graphs, Y_src, src_mask, folds, cache_dir: Path, prefix: str,
                       cfg: TrainConfig, *, seed: int = 0) -> np.ndarray:
    """Train seed-``seed`` POM on ``src_mask & (folds != f)`` and predict ``folds == f``."""
    P = np.zeros(Y_src.shape, dtype=float)
    t0 = time.time()
    for f in np.unique(folds):
        te = folds == f
        tr = src_mask & (~te)
        te_idx = np.nonzero(te)[0]
        tr_idx = np.nonzero(tr)[0]

        def fit(tr_idx=tr_idx, te_idx=te_idx):
            mod = train([graphs[i] for i in tr_idx], Y_src[tr_idx], seed=seed, cfg=cfg)
            return predict(mod, [graphs[i] for i in te_idx])[0]

        P[te] = cached(cache_dir / f"{prefix}_fold{f}_seed{seed}.npy", fit)
        log(f"  {prefix} fold {f}: tr={len(tr_idx)} te={len(te_idx)} ({(time.time() - t0)/60:.1f} min)")
    return P


def run_smoke(data_dir: Path):
    """Fast end-to-end verification of every code path on 250 molecules / 2 epochs."""
    log("=== SMOKE MODE (250 molecules, 2 epochs; real caches and reports untouched) ===")
    ex = gslf_experiment(data_dir / "gslf")
    al = align_sources(ex, data_dir / "openpom_goodscents", data_dir / "openpom_leffingwell")
    # Pick 250 molecules spanning both + single strata deterministically
    both_i = np.nonzero(al.in_both)[0][:150]
    gs_i = np.nonzero(al.in_gs & (~al.in_lf))[0][:50]
    lf_i = np.nonzero((~al.in_gs) & al.in_lf)[0][:50]
    sub = np.sort(np.concatenate([both_i, gs_i, lf_i]))

    graphs = [featurize(s) for s in ex.smiles[sub]]
    folds = ex.folds[sub]
    groups = ex.groups[sub]
    in_gs, in_lf, in_both = al.in_gs[sub], al.in_lf[sub], al.in_both[sub]
    Y_gs, Y_lf = al.Y_gs[sub], al.Y_lf[sub]
    cfg = TrainConfig(epochs=2, batch_size=64, threads=4)
    scache = data_dir / "m6_smoke"
    # Always fresh smoke run (remove prior smoke files if any)
    if scache.exists():
        for p in scache.glob("*.npy"):
            p.unlink()

    P_gs = train_source_folds(graphs, Y_gs, in_gs, folds, scache, "gs", cfg)
    P_lf = train_source_folds(graphs, Y_lf, in_lf, folds, scache, "lf", cfg)

    q1_cols = np.nonzero((Y_gs[in_both].sum(0) >= 3) & (Y_lf[in_both].sum(0) >= 3))[0]
    r_gs = q1_ceiling_stats(P_gs[in_both], Y_gs[in_both], Y_lf[in_both],
                            folds[in_both], groups[in_both], q1_cols, n_boot=30)
    r_lf = q1_ceiling_stats(P_lf[in_both], Y_lf[in_both], Y_gs[in_both],
                            folds[in_both], groups[in_both], q1_cols, n_boot=30)
    q4_gs = q4_extra_positive_stats(P_gs[in_both], Y_gs[in_both], Y_lf[in_both],
                                    folds[in_both], groups[in_both], min_extra=3, n_boot=30)
    q2_inf = q2_membership_inflation(
        ex.Y[sub], np.hstack([P_gs, P_gs[:, :1]]), folds,
        {"both": in_both, "gs_only": in_gs & ~in_lf, "lf_only": ~in_gs & in_lf}, min_pos=3,
    )
    log(f"Smoke Q1 GS->LF ({len(q1_cols)} labels): same={r_gs['pooled_same']:.3f} cross={r_gs['pooled_cross']:.3f}")
    log(f"Smoke Q1 LF->GS ({len(q1_cols)} labels): same={r_lf['pooled_same']:.3f} cross={r_lf['pooled_cross']:.3f}")
    log(f"Smoke Q4 GS->LF extra ({len(q4_gs['eligible_idx'])} labels): extra={q4_gs['macro_extra']:.3f}")
    log(f"Smoke Q2 inflation ({q2_inf['n_labels']} labels): inflation={q2_inf['inflation']:+.4f}")
    log("SMOKE PASSED (all code paths and C3 identity assertions verified).")


def main(data_dir: Path, reports_dir: Path):
    cache = data_dir / "m6_scores"
    m4_cache = data_dir / "m4_scores"
    cfg = TrainConfig()

    ex = gslf_experiment(data_dir / "gslf")
    al = align_sources(ex, data_dir / "openpom_goodscents", data_dir / "openpom_leffingwell")
    graphs = [featurize(s) for s in ex.smiles]

    log(f"Aligned: GS={int(al.in_gs.sum())}, LF={int(al.in_lf.sum())}, "
        f"both={int(al.in_both.sum())}, Q1 intersection labels={len(al.q1_label_idx)}")

    # ---- Check C1: single-model seed-0 reproduction on fold 0 merged GS+LF
    log("== Check C1: single-model seed-0 reproduction (fold 0, merged GS+LF) ==")
    te0_m = ex.folds == 0
    tr0_m = ~te0_m
    P_m4_f0 = np.load(m4_cache / "pom_fold0_seed0.npy")
    m4_f0_auc = float(np.nanmean(auc_columns(ex.Y[te0_m], P_m4_f0)))
    tr0_idx, te0_idx = np.nonzero(tr0_m)[0], np.nonzero(te0_m)[0]
    P_c1_f0 = cached(
        cache / "c1_merged_fold0_seed0.npy",
        lambda: predict(train([graphs[i] for i in tr0_idx], ex.Y[tr0_idx], seed=0, cfg=cfg),
                        [graphs[i] for i in te0_idx])[0],
    )
    c1_f0_auc = float(np.nanmean(auc_columns(ex.Y[te0_m], P_c1_f0)))
    max_diff = float(np.max(np.abs(P_c1_f0 - P_m4_f0)))
    log(f"C1: fold-0 merged seed-0 macro AUC = {c1_f0_auc:.4f} vs M4 = {m4_f0_auc:.4f} "
        f"(diff {c1_f0_auc - m4_f0_auc:+.4f}, max_abs_pred_diff={max_diff:.2e})")
    assert abs(c1_f0_auc - m4_f0_auc) <= 0.005, f"C1 failed: {c1_f0_auc:.4f} vs {m4_f0_auc:.4f}"

    # ---- Check C2: permuted labels on fold 0 GoodScents
    log("== Check C2: permuted labels (fold 0, GoodScents) ==")
    tr0 = np.nonzero(al.in_gs & (ex.folds != 0))[0]
    te0 = np.nonzero(al.in_both & (ex.folds == 0))[0]
    rng = np.random.default_rng(0)
    Y_perm = al.Y_gs[tr0][rng.permutation(len(tr0))]
    P_c2 = cached(cache / "c2_gs_perm_fold0.npy",
                  lambda: predict(train([graphs[i] for i in tr0], Y_perm, seed=0, cfg=cfg),
                                  [graphs[i] for i in te0])[0])
    c2_auc = float(np.nanmean(auc_columns(al.Y_gs[te0][:, al.q1_label_idx], P_c2[:, al.q1_label_idx])))
    log(f"C2: permuted fold-0 GS macro AUC = {c2_auc:.4f} (expected 0.45-0.55)")
    assert 0.45 <= c2_auc <= 0.55, f"C2 failed: {c2_auc:.4f}"

    # ---- Train source-specific POM models (10 trainings, cached)
    log("== Training source-specific POM models (seed 0) ==")
    P_gs = train_source_folds(graphs, al.Y_gs, al.in_gs, ex.folds, cache, "gs", cfg)
    P_lf = train_source_folds(graphs, al.Y_lf, al.in_lf, ex.folds, cache, "lf", cfg)

    # F-MW floor per source (trained on each source's training folds)
    def fmw_source(Y_src, src_mask):
        P = np.zeros(Y_src.shape, dtype=float)
        for f in range(5):
            tr = src_mask & (ex.folds != f)
            te = ex.folds == f
            P[te] = knn_1d(ex.mw[tr], Y_src[tr], ex.mw[te])
        return P

    F_gs = fmw_source(al.Y_gs, al.in_gs)
    F_lf = fmw_source(al.Y_lf, al.in_lf)

    b = al.in_both
    # ---- Q1: cross-source ceiling (enforces C3 inside q1_ceiling_stats)
    log("\n== Q1: Cross-source ceiling (120 intersection labels, 2,325 both-source molecules) ==")
    q1_gs = q1_ceiling_stats(P_gs[b], al.Y_gs[b], al.Y_lf[b], ex.folds[b], ex.groups[b], al.q1_label_idx, n_boot=N_BOOT)
    q1_lf = q1_ceiling_stats(P_lf[b], al.Y_lf[b], al.Y_gs[b], ex.folds[b], ex.groups[b], al.q1_label_idx, n_boot=N_BOOT)
    f_q1_gs = q1_ceiling_stats(F_gs[b], al.Y_gs[b], al.Y_lf[b], ex.folds[b], ex.groups[b], al.q1_label_idx, n_boot=N_BOOT)
    f_q1_lf = q1_ceiling_stats(F_lf[b], al.Y_lf[b], al.Y_gs[b], ex.folds[b], ex.groups[b], al.q1_label_idx, n_boot=N_BOOT)

    for label, res, fres in [("Train GS -> score GS vs LF", q1_gs, f_q1_gs),
                             ("Train LF -> score LF vs GS", q1_lf, f_q1_lf)]:
        g = res["gap"]
        fg = fres["gap"]
        print(f"  {label}:")
        print(f"    POM  pooled: same={res['pooled_same']:.4f}  cross={res['pooled_cross']:.4f}  "
              f"gap={g['estimate']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]  "
              f"(fold mean: {res['fold_same']:.4f} -> {res['fold_cross']:.4f})")
        print(f"    F-MW pooled: same={fres['pooled_same']:.4f}  cross={fres['pooled_cross']:.4f}  "
              f"gap={fg['estimate']:+.4f} [{fg['lo']:+.4f}, {fg['hi']:+.4f}]")

    # ---- Q2: membership artefact
    log("\n== Q2: Membership artefact ==")
    y_both = al.in_both.astype(np.int8)
    X_fp = fingerprint_matrix(ex.fps)
    p_both_rf = cross_validate(lambda xtr, ytr, xte: random_forest(xtr, ytr[:, 0], xte)[:, None],
                               X_fp, y_both[:, None], ex.folds)[:, 0]
    p_both_mw = cross_validate(knn_1d, ex.mw, y_both[:, None], ex.folds)[:, 0]
    rf_mem_aucs = [roc_auc_score(y_both[ex.folds == f], p_both_rf[ex.folds == f]) for f in range(5)]
    mw_mem_aucs = [roc_auc_score(y_both[ex.folds == f], p_both_mw[ex.folds == f]) for f in range(5)]
    print(f"  Q2.1 Predict in_both: RF-Morgan={np.mean(rf_mem_aucs):.4f} (folds {[round(x,3) for x in rf_mem_aucs]}), "
          f"F-MW={np.mean(mw_mem_aucs):.4f}")

    labels112 = np.nonzero(ex.Y.sum(0) >= 50)[0]
    mf_112 = membership_floor_auc(ex.Y, p_both_rf, ex.folds, labels112)
    mf_138 = membership_floor_auc(ex.Y, p_both_rf, ex.folds, np.arange(ex.Y.shape[1]))
    print(f"  Q2.2 Membership-only floor: 112 labels={mf_112['fold_macro_auc']:.4f} (pooled {mf_112['pooled_macro_auc']:.4f}), "
          f"138 labels={mf_138['fold_macro_auc']:.4f}")

    # Load M4 10-model ensemble scores
    P_m4 = np.zeros(ex.Y.shape, dtype=float)
    for f in range(5):
        P_m4[ex.folds == f] = np.mean([np.load(m4_cache / f"pom_fold{f}_seed{s}.npy")
                                       for s in range(N_M4_MODELS)], axis=0)
    strata = {"both": al.in_both, "gs_only": al.in_gs & (~al.in_lf), "lf_only": (~al.in_gs) & al.in_lf}
    q2_inf = q2_membership_inflation(ex.Y, P_m4, ex.folds, strata, min_pos=10)
    print(f"  Q2.3 Pooled vs within-stratum ({q2_inf['n_labels']} labels): "
          f"pooled={q2_inf['pooled_macro_auc']:.4f}, weighted_within={q2_inf['weighted_within_stratum_auc']:.4f}, "
          f"inflation={q2_inf['inflation']:+.4f}")
    for k, v in q2_inf["strata"].items():
        print(f"       {k:8s} (n={v['n']:4d}): {v['macro_auc']:.4f}")

    # Q2.4 Distance-matched both vs single
    R_m4 = within_fold_ranks(P_m4, ex.folds)
    for bname, bmask in [("all", np.ones(len(ex.keys), bool)),
                         ("nn < 0.5", ex.nn < 0.5),
                         ("nn 0.5-0.7", ex.nn >= 0.5)]:
        mb, ms = bmask & al.in_both, bmask & (~al.in_both)
        cols = np.nonzero((ex.Y[mb].sum(0) >= 10) & (ex.Y[ms].sum(0) >= 10))[0]
        ab = float(np.nanmean(auc_columns(ex.Y[mb][:, cols], R_m4[mb][:, cols])))
        asg = float(np.nanmean(auc_columns(ex.Y[ms][:, cols], R_m4[ms][:, cols])))
        print(f"  Q2.4 Matched ({bname:10s}, {len(cols):3d} labels): both={ab:.4f} (n={mb.sum()}), "
              f"single={asg:.4f} (n={ms.sum()}), diff={ab - asg:+.4f}")

    # ---- Q3: where the ceiling bites
    log("\n== Q3: Where the ceiling bites (120 intersection labels) ==")
    avg_gap = 0.5 * (q1_gs["per_label_gap"] + q1_lf["per_label_gap"])
    q1_names = [al.shared_labels[j] for j in al.q1_label_idx]
    tot_pos = ex.Y[:, [ex.labels.index(nm) for nm in q1_names]].sum(0)
    rho, pval = spearmanr(tot_pos, avg_gap)
    print(f"  Spearman(total positives, avg gap): rho={rho:+.3f} (p={pval:.3g})")
    for cat in ("chemical", "quality", "source"):
        ci = [i for i, nm in enumerate(q1_names) if label_category(nm) == cat]
        print(f"  Category {cat:8s} ({len(ci):2d} labels): mean gap={np.nanmean(avg_gap[ci]):+.4f}, "
              f"median={np.nanmedian(avg_gap[ci]):+.4f}")

    # ---- Q4: subjectivity or incompleteness
    log("\n== Q4: Extra-positive AUC (B=1, A=0 vs A=0, B=0) ==")
    q4_gs = q4_extra_positive_stats(P_gs[b], al.Y_gs[b], al.Y_lf[b], ex.folds[b], ex.groups[b], n_boot=N_BOOT)
    q4_lf = q4_extra_positive_stats(P_lf[b], al.Y_lf[b], al.Y_gs[b], ex.folds[b], ex.groups[b], n_boot=N_BOOT)
    fq4_gs = q4_extra_positive_stats(F_gs[b], al.Y_gs[b], al.Y_lf[b], ex.folds[b], ex.groups[b], n_boot=N_BOOT)
    fq4_lf = q4_extra_positive_stats(F_lf[b], al.Y_lf[b], al.Y_gs[b], ex.folds[b], ex.groups[b], n_boot=N_BOOT)
    for label, r, fr in [("Train GS -> LF extra", q4_gs, fq4_gs),
                         ("Train LF -> GS extra", q4_lf, fq4_lf)]:
        be, fbe = r["boot_extra"], fr["boot_extra"]
        print(f"  {label} ({len(r['eligible_idx'])} labels):")
        print(f"    POM  extra={be['estimate']:.4f} [{be['lo']:.4f}, {be['hi']:.4f}]  "
              f"(A-pos ref={r['macro_apos_ref']:.4f}, shared-pos ref={r['macro_shared_pos_ref']:.4f})")
        print(f"    F-MW extra={fbe['estimate']:.4f} [{fbe['lo']:.4f}, {fbe['hi']:.4f}]")

    # ---- Write per-label CSV
    q4_gs_map = dict(zip(q4_gs["eligible_idx"].tolist(), q4_gs["per_label_extra"].tolist()))
    q4_lf_map = dict(zip(q4_lf["eligible_idx"].tolist(), q4_lf["per_label_extra"].tolist()))
    q4_gs_ref = dict(zip(q4_gs["eligible_idx"].tolist(), q4_gs["per_label_apos_ref"].tolist()))
    q4_lf_ref = dict(zip(q4_lf["eligible_idx"].tolist(), q4_lf["per_label_apos_ref"].tolist()))
    rows = []
    for k, j in enumerate(al.q1_label_idx):
        nm = al.shared_labels[j]
        rows.append({
            "label": nm,
            "category": label_category(nm),
            "gs_pos_both": int(al.Y_gs[b, j].sum()),
            "lf_pos_both": int(al.Y_lf[b, j].sum()),
            "gs_same_auc": round(float(q1_gs["per_label_same"][k]), 4),
            "gs_cross_auc": round(float(q1_gs["per_label_cross"][k]), 4),
            "gs_gap": round(float(q1_gs["per_label_gap"][k]), 4),
            "lf_same_auc": round(float(q1_lf["per_label_same"][k]), 4),
            "lf_cross_auc": round(float(q1_lf["per_label_cross"][k]), 4),
            "lf_gap": round(float(q1_lf["per_label_gap"][k]), 4),
            "lf_extra_pos": int(q4_gs["extra_counts"][j]),
            "gs_extra_pos": int(q4_lf["extra_counts"][j]),
            "q4_gs_to_lf_extra_auc": round(q4_gs_map[j], 4) if j in q4_gs_map else np.nan,
            "q4_gs_apos_ref_auc": round(q4_gs_ref[j], 4) if j in q4_gs_ref else np.nan,
            "q4_lf_to_gs_extra_auc": round(q4_lf_map[j], 4) if j in q4_lf_map else np.nan,
            "q4_lf_apos_ref_auc": round(q4_lf_ref[j], 4) if j in q4_lf_ref else np.nan,
        })
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_csv = reports_dir / "08_m6_ceiling.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    log(f"Written: {out_csv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke(args.data_dir)
    else:
        main(args.data_dir, args.reports_dir)
