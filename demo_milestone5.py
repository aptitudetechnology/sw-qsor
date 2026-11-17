"""Milestone 5: does POM's learned representation beat sw-enose's descriptors on receptors?

Usage: python demo_milestone5.py --sw-enose-dir ../sw-enose [--data-dir DIR]

Runs plan-milestone-5.md (committed 4139a99) in its order: train the POM models (cached),
checks C1-C3 and stop on failure, then the comparison and the verdict.

sw-enose's M2OR data is read from --sw-enose-dir and never copied here. Nothing imports
sw-enose; sw_qsor.receptors is a port with an equivalence test.

Points the plan leaves open, resolved here and printed:
  - The learner trains on the 59 receptors' training-fold pairs only, matching the plan's
    framing ("on the 59 receptors", 2,730 pairs), not on all 1,020 receptors.
  - The 59 are selected by total positives across all folds. That selection uses labels, but
    it is identical for every model compared, so it cannot favour one.
  - C2 permutes the response column across all screened pairs of the 59 (seed 0).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from sw_qsor.experiment import gslf_experiment
from sw_qsor.identity import connectivity_key
from sw_qsor.pom import TrainConfig, featurize, predict, train
from sw_qsor.receptors import (
    agonist_profile,
    descriptors,
    load_m2or,
    load_structures,
    observed,
    receptor_rate,
)
from sw_qsor.splits import assign_folds, morgan_fingerprints, similarity_components

REPO_ROOT = Path(__file__).resolve().parent
MIN_POS = 5
CFG = TrainConfig()
SMOKE = False
SW_ENOSE_FLOOR = 0.791  # per-fold mean on sw-enose's own random-molecule split (audit note)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def fit_predict(Xtr, ytr, Xte):
    m = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, list(m.classes_).index(1)]


def main(data_dir, sw_enose_dir, reports):
    cache = data_dir / ("m5_smoke_models" if SMOKE else "m5_models")
    cache.mkdir(parents=True, exist_ok=True)
    d = Path(sw_enose_dir)

    # ---- data
    m = load_m2or(d / "data/m2or/repo/M2OR_20230428.csv")
    R, O, Y = observed(m)
    Y = Y.astype(int)
    n_rec, n_od = m["y"].shape
    smi = load_structures(d / "data/m2or/odorant_structures.csv")
    S = [smi[k] for k in m["odorants"]]
    pos = np.array([int(Y[R == r].sum()) for r in range(n_rec)])
    sel = np.nonzero(pos >= MIN_POS)[0]
    keep = np.isin(R, sel)
    log(f"M2OR: {len(Y)} pairs, {n_rec} receptors, {n_od} odorants. "
        f"{len(sel)} receptors with >= {MIN_POS} positives: {int(keep.sum())} pairs, "
        f"{int(Y[keep].sum())} positives")

    # ---- rule-3 folds over the union of GS+LF and the 180
    ex = gslf_experiment(data_dir / "gslf")
    ck = [connectivity_key(s) for s in S]
    reps = dict(zip(ex.keys, ex.smiles))
    for k, s in zip(ck, S):
        reps.setdefault(k, s)
    ukeys = list(reps)
    ug = similarity_components(morgan_fingerprints([reps[k] for k in ukeys]), keys=ukeys)
    gof = dict(zip(ukeys, ug.tolist()))
    groups180 = np.array([gof[k] for k in ck])
    folds = assign_folds(groups180, ck, k=5)
    inside = np.array([k in set(ex.keys) for k in ck])
    log(f"Union {len(ukeys)} molecules; 180 M2OR in {len(set(groups180))} rule-3 groups; "
        f"folds {np.bincount(folds).tolist()}; {int(inside.sum())} of 180 inside GS+LF")

    # ---- POM models: E-held (per fold, test groups removed) and E-all
    graphs180 = [featurize(s) for s in S]
    gslf_graphs = [featurize(s) for s in ex.smiles]
    gslf_group = np.array([gof[k] for k in ex.keys])

    def pom_embed(name, train_mask):
        f = cache / f"{name}.npy"
        if f.exists():
            return np.load(f)
        idx = np.nonzero(train_mask)[0]
        log(f"  training POM {name}: {len(idx)} GS+LF molecules")
        mod = train([gslf_graphs[i] for i in idx], ex.Y[idx], seed=0, cfg=CFG)
        emb = predict(mod, graphs180)[1]
        np.save(f, emb)
        return emb

    t0 = time.time()
    E_held = {}
    for fo in range(5):
        tg = set(groups180[folds == fo].tolist())
        mask = ~np.isin(gslf_group, list(tg))
        E_held[fo] = pom_embed(f"eheld_fold{fo}", mask)
        log(f"  E-held fold {fo}: excluded {int((~mask).sum())} GS+LF molecules "
            f"({(time.time() - t0) / 60:.0f} min)")
    E_all = pom_embed("eall", np.ones(len(ex.smiles), bool))
    log(f"POM models done ({(time.time() - t0) / 60:.0f} min)")

    D = np.array([descriptors(s) for s in S])

    # ---- scoring
    def run(features, label, permute=False, profile=False):
        """features: fold -> (molecules, k) array, or a single array used for every fold."""
        rng = np.random.default_rng(0)
        Yw = Y.copy()
        if permute:
            Yw = Yw.copy()
            Yw[keep] = rng.permutation(Yw[keep])
        aucs = []
        for fo in range(5):
            te_mol = folds == fo
            te = keep & te_mol[O]
            tr = keep & ~te_mol[O]
            rate = receptor_rate(R, Yw, tr, n_rec)
            cols = [rate[R][:, None]]
            F = features[fo] if isinstance(features, dict) else features
            if F is not None:
                cols.append(F[O])
                if profile:
                    cols.append(agonist_profile(F, R, O, Yw, tr, n_rec))
            X = np.hstack(cols)
            p = fit_predict(X[tr], Yw[tr], X[te])
            aucs.append(roc_auc_score(Yw[te], p))
        a = np.array(aucs)
        print(f"   {label:34s} {np.round(a, 3).tolist()}  mean {a.mean():.4f}")
        return a

    print("\n== Checks (before anything is read)")
    r0 = run(None, "R0: receptor rate alone, the 59, rule-3 folds")
    # C1 (amended): the port must reproduce sw-enose's floor under sw-enose's own conditions.
    rng0 = np.random.default_rng(0)
    od_fold = rng0.integers(0, 5, n_od)
    ref = []
    for k in range(5):
        te, tr = od_fold[O] == k, od_fold[O] != k
        ref.append(roc_auc_score(Y[te], receptor_rate(R, Y, tr, n_rec)[R[te]]))
    ref = float(np.mean(ref))
    ok1 = abs(ref - SW_ENOSE_FLOOR) < 0.01
    print(f"C1. Ported receptor term under sw-enose's own conditions (all {n_rec} receptors, "
          f"its random split): {ref:.4f} vs its audited {SW_ENOSE_FLOOR} "
          f"(pass within 0.01): {'pass' if ok1 else 'FAIL'}")
    print(f"    Reported, gating nothing: the floor on the 59 receptors under rule-3 folds is "
          f"{r0.mean():.4f}. {int((pos == 0).sum())} receptors have no agonist, and their "
          f"all-negative pairs are most of sw-enose's headline floor.")
    if not ok1 and not SMOKE:
        print("C1 FAILED: the ported receptor term does not match sw-enose. Stop, per the plan.")
        return

    pd_ = run(D, "C2: D, permuted labels", permute=True)
    pe_ = run(E_held, "C2: E-held, permuted labels", permute=True)
    ok2 = all(0.45 <= x.mean() <= 0.55 for x in (pd_, pe_))
    print(f"C2. Permuted labels: D {pd_.mean():.4f}, E-held {pe_.mean():.4f} "
          f"(pass 0.45-0.55): {'pass' if ok2 else 'FAIL'}")
    if not ok2 and not SMOKE:
        print("C2 FAILED: something leaks. Stop, per the plan.")
        return

    # C3 (amended): distinct except where the featurised graphs are identical.
    gsig = [(g.x.tobytes(), g.edge_index.tobytes(), g.edge_attr.tobytes()) for g in graphs180]
    n_graph = len(set(gsig))
    bad = [fo for fo in range(5)
           if len(np.unique(np.round(E_held[fo], 6), axis=0)) != n_graph
           or E_held[fo].shape != (len(S), 256)]
    ok3 = not bad
    print(f"C3. Embedding sanity: {len(S)} molecules give {n_graph} distinct featurised "
          f"graphs; each fold model must give exactly {n_graph} distinct embeddings: "
          f"{'pass' if ok3 else f'FAIL (folds {bad})'}")
    coll = {}
    for i, sig in enumerate(gsig):
        coll.setdefault(sig, []).append(i)
    for v in (v for v in coll.values() if len(v) > 1):
        print("    collapsed (identical graphs, no stereochemistry in the featuriser): "
              + " | ".join(m["names"][i] for i in v))
    if not ok3 and not SMOKE:
        return

    # ---- the comparison
    print("\n== Representations (pooled AUC over the 59 receptors' pairs, per fold)")
    res = {"R0": r0, "D": run(D, "D: 20 descriptors")}
    res["E-held"] = run(E_held, "E-held: POM embedding (primary)")
    res["E-all"] = run(E_all, "E-all: POM embedding, in-sample")
    E20 = {}
    for fo in range(5):
        tr_mol = folds != fo
        E20[fo] = PCA(n_components=20, random_state=0).fit(E_held[fo][tr_mol]).transform(E_held[fo])
    res["E-20"] = run(E20, "E-20: embedding, 20 components")
    res["D+profile"] = run(D, "D + agonist profile", profile=True)
    res["E-held+profile"] = run(E_held, "E-held + agonist profile", profile=True)

    print("\n== The bar")
    marg = res["E-held"] - res["D"]
    over_floor = (res["E-held"] - res["R0"]).mean()
    c1 = marg.mean() >= 0.03
    c2 = (marg > 0).all()
    c3 = over_floor >= 0.05
    print(f"Paired margin E-held over D per fold: {np.round(marg, 4).tolist()}")
    print(f"  mean margin >= 0.03:           {marg.mean():+.4f}  {'yes' if c1 else 'no'}")
    print(f"  positive in all 5 folds:       {int((marg > 0).sum())}/5  {'yes' if c2 else 'no'}")
    print(f"  E-held over R0 >= 0.05:        {over_floor:+.4f}  {'yes' if c3 else 'no'}")
    success = c1 and c2 and c3
    failure = marg.mean() < 0.01 or (marg <= 0).sum() >= 2
    print(f"VERDICT: {'SUCCESS' if success else 'FAILURE' if failure else 'INCONCLUSIVE'}")

    print("\n== Secondary (decides nothing)")
    for k in ["D", "E-held", "E-all", "E-20", "D+profile", "E-held+profile"]:
        g = res[k] - res["R0"]
        print(f"   {k:16s} over R0: {g.mean():+.4f}  (folds up {int((g > 0).sum())}/5)")
    ea = res["E-all"] - res["E-held"]
    print(f"   E-all over E-held (how much the in-sample embedding flatters itself): "
          f"{ea.mean():+.4f}")

    big = np.nonzero(pos >= 10)[0]
    kb = np.isin(R, big)
    sub = []
    for fo in range(5):
        te_mol = folds == fo
        te = kb & te_mol[O]
        tr = keep & ~te_mol[O]
        rate = receptor_rate(R, Y, tr, n_rec)
        row = {}
        for k, F in [("D", D), ("E-held", E_held)]:
            Fv = F[fo] if isinstance(F, dict) else F
            X = np.hstack([rate[R][:, None], Fv[O]])
            row[k] = roc_auc_score(Y[te], fit_predict(X[keep & ~te_mol[O]], Y[tr], X[te]))
        sub.append(row)
    sd = pd.DataFrame(sub)
    print(f"   the {len(big)} receptors with >= 10 positives: D {sd.D.mean():.4f}, "
          f"E-held {sd['E-held'].mean():.4f}, margin {(sd['E-held'] - sd.D).mean():+.4f}")

    out = pd.DataFrame(res, index=[f"fold{i}" for i in range(5)])
    out.loc["mean"] = out.mean()
    out.round(4).to_csv(reports / "07_m5_per_fold.csv")
    emb = pd.DataFrame(E_all, index=pd.Index(m["odorants"], name="inchikey"))
    emb.columns = [f"e{i}" for i in range(emb.shape[1])]
    path = reports / "07_pom_embedding.csv.gz"
    with __import__("gzip").open(path, "wt") as f:
        f.write("# POM 256-d embedding for sw-enose's 180 M2OR odorants, from one model\n"
                "# trained on all 4,981 GS+LF molecules (sw_qsor.pom, OpenPOM settings,\n"
                "# 62 epochs, seed 0, CPU). sw-qsor milestone 5, 18 Nov 2026.\n")
        emb.round(6).to_csv(f)
    log(f"Written: {reports / '07_m5_per_fold.csv'}, {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--sw-enose-dir", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true",
                    help="1-epoch POM models, separate cache, output outside reports/")
    a = ap.parse_args()
    out = REPO_ROOT / "reports"
    if a.smoke:
        CFG = TrainConfig(epochs=1)
        SMOKE = True
        out = a.data_dir / "m5_smoke"
        out.mkdir(parents=True, exist_ok=True)
        print("SMOKE RUN: 1-epoch models; every number below is meaningless.")
    main(a.data_dir, a.sw_enose_dir, out)
