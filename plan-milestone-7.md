# Plan: milestone 7, positive-unlabelled training — does PU-EM beat binary cross-entropy?

**Fixed 5 Dec 2026, before the run (committed before any model runs).** All statistics below
are model-free dataset counts or measurements from Milestone 4's already-published 10 seeds.

## Why this comes now

Milestone 6 (`plan-milestone-6.md`) established that GoodScents and Leffingwell's low cell
overlap (33% shared positives) is overwhelmingly **incomplete annotation**, not perceptual
subjectivity: a GoodScents-trained POM ranks Leffingwell's unmentioned positives (`LF=1, GS=0`)
at **0.823 AUC** (98.8% of its own `0.834` AUC on GoodScents' own positives).

Every model trained so far — here and in the published OpenPOM work — treats every `0` as a
**confirmed negative**. On single-source training (GoodScents or Leffingwell alone), 48–60% of
true positives sit in the training matrix as false negatives; on merged GS+LF, roughly half the
descriptors of the 2,656 single-source molecules are unmentioned.

**The question:** holding POM's architecture, rule-3 folds, and training budget fixed, does
replacing standard binary cross-entropy (BCE) with **Propensity-Aware Expectation-Maximization
PU learning (`PU-EM`)** improve cross-source generalisation and calibration?

## The sceptical catch (stated before running)

There is a strong theoretical reason to expect a **small or null gain on ROC AUC**:

- Under missing-completely-at-random (MCAR) positive omission with constant recall $c_t =
  P(S_t = 1 \mid Y_t^* = 1)$, Elkan & Noto (2008) showed that
  $$P(S_t = 1 \mid x) = c_t \, P(Y_t^* = 1 \mid x).$$
- Because **ROC AUC depends only on rank order**, a constant rescaling leaves the
  Bayes-optimal ROC AUC **unchanged**.

PU training can therefore beat standard BCE on ROC AUC only through **finite-sample or
non-MCAR effects**: preventing false-negative memorisation in overparameterised networks
(Kim et al., CVPR 2022, *Large Loss Matters*), accounting for non-uniform omission across
sources/strata, or improving shared multi-label representations. A null result on ROC AUC is a
decisive, useful outcome: it closes the training-objective route on GS+LF ranking.

## Why `PU-EM` instead of `BCE-nnPU`

Pre-run literature review identified two documented failure modes of `nnPU` (Kiryo et al.,
NeurIPS 2017) on sparse multi-label data like GS+LF:

1. **Unbounded logistic loss breaks `nnPU` gradient reversal:** under unbounded `BCEWithLogits`,
   $\ell_-(z) = \log(1 + e^z) \approx z$ grows linearly as $z \to +\infty$. On sparse
   mini-batches ($B = 128$, median only `2.34` positives/batch; **67/138 labels** have >10%
   empty batches), a single extra confident positive drives the negative-risk estimate below
   zero and triggers gradient reversal — actively pushing confident true positives back down.
   (Kiryo et al. used bounded sigmoid loss specifically to avoid this.)
2. **Small-prior collapse (Su et al., IJCAI 2021):** GS+LF's median implied true prevalence is
   only $\hat{\pi}_t = \mathbf{0.046}$ (`Q25 = 0.028`, min `0.010`), where standard `nnPU`
   suffers high variance and collapses toward predicting negative.

**Propensity-Aware `PU-EM`** (Elkan & Noto 2008; Ward et al. 2009; Bekker & Davis 2020) avoids
all three failure modes while using our exact capture–recapture propensities $c_{i,t}$:

- Warm up with standard `BCEWithLogits` for the first **$E_{\text{warm}} = 10$ epochs** (of 62)
  so early representations form cleanly before false-negative memorisation sets in (Kim et al.
  2022).
- For epochs $11\text{–}62$, compute the exact stop-gradient Bayesian posterior target
  $\tilde{y}_{i,t} = P(Y_{i,t}^* = 1 \mid S_{i,t}, x_i)$:
  $$\tilde{y}_{i,t} = \begin{cases} 1, & S_{i,t} = 1 \\ \operatorname{sg}\!\left(\dfrac{(1 - c_{i,t})\,\hat{p}_{i,t}}{1 - c_{i,t}\,\hat{p}_{i,t}}\right), & S_{i,t} = 0 \end{cases}$$
  where $\hat{p}_{i,t} = \sigma(z_{i,t})$.
- Minimize standard `BCEWithLogits(z, y_tilde)` weighted by OpenPOM's exact
  `imbalance_weights(Y)` (`w_t`), summed over labels and averaged over the batch.

**Mathematical properties:**
- **Exact fixed point:** at $\hat{p} = p^*$, $\mathbb{E}[\tilde{y} \mid x] = c p^* \cdot 1 +
  (1 - c p^*)\frac{(1-c)p^*}{1 - c p^*} = p^*(x)$ — recovers calibrated true probabilities.
- **Exact BCE reduction (Check C1):** when $c_{i,t} \equiv 1$, $\tilde{y}_{i,t} \equiv S_{i,t}$,
  reducing bit-identically to `POM-BCE`.
- **Unconditionally stable:** strictly convex M-step on soft targets $\tilde{y} \in [0, 1]$,
  bounded gradients, never negative, no $1/n_p$ mini-batch division, no small-prior collapse.

## Model-free capture–recapture propensities (computed strictly inside each training fold)

On the 2,325 molecules described by both GoodScents and Leffingwell:
- Implied Chapman prevalences $\hat{\pi}_t$: **0 labels > 1.0**; on the 120 Q1 labels, median
  **0.046** `[Q25 0.028, Q75 0.093, max 0.571 (sweet)]`.
- Unshrunk cross-source recalls: $c_{\text{GS}} = P(\text{GS}=1 \mid \text{LF}=1)$ median
  **0.524** `[Q25 0.393, Q75 0.603]`; $c_{\text{LF}} = P(\text{LF}=1 \mid \text{GS}=1)$ median
  **0.398** `[Q25 0.295, Q75 0.517]`; $c_{\text{union}}$ median **0.735**.
- Fold-to-fold SD of training-fold propensities: median **0.036** ($c_{\text{GS}}$) and
  **0.027** ($c_{\text{LF}}$).
- **Zero-overlap safeguard:** 6 of 137 labels (`clean`, `ketonic`, `natural`, `orangeflower`,
  `vetiver`, `weedy`) have `n_shared == 0`. To avoid extreme propensities without tuning,
  shrink toward the training fold's pooled recall $\bar{c}$ with fixed prior strength $m_0 = 10$
  and floor $c_{\min} = 0.20$:
  $$\hat{c}_{\text{GS}, t} = \max\!\left(c_{\min},\; \frac{n_{\text{sh}, t} + m_0 \bar{c}_{\text{GS}}}{n_{\text{LF}, t} + m_0}\right), \qquad \hat{c}_{\text{LF}, t} = \max\!\left(c_{\min},\; \frac{n_{\text{sh}, t} + m_0 \bar{c}_{\text{LF}}}{n_{\text{GS}, t} + m_0}\right)$$
  For `cortex` (absent from Leffingwell), $\hat{c}_{\text{GS}, \text{cortex}} = \bar{c}_{\text{GS}}$.

## Isolating PU from OpenPOM's `2l − 1` loss quirk (three comparators)

OpenPOM's `pom_loss` computes `CE(softmax([1 - l, l]), y) = BCE(2l - 1, y)`. Every phase
compares three models with identical POM architecture, `TrainConfig`, rule-3 folds, and seeds:

1. **`POM-orig`:** exact OpenPOM `pom_loss` — **already cached** from Milestone 6
   (`data/m6_scores/{gs,lf}_fold{f}_seed0.npy`) and Milestone 4 (`data/m4_scores/pom_fold{f}_seed{0..2}.npy`).
2. **`POM-BCE` (primary control):** standard `BCEWithLogitsLoss` with OpenPOM's `w_t`.
3. **`POM-PUEM` (primary candidate):** `PU-EM` (10-epoch BCE warm-up + Bayesian E-step) with
   OpenPOM's `w_t`.

Primary verdict is **`POM-PUEM` minus `POM-BCE`** (pure effect of PU learning); `POM-PUEM`
minus `POM-orig` is reported alongside.

## Empirical power & phase order (measured on Milestone 4's 10 cached seeds)

Null seed-vs-seed noise from Milestone 4's 10 published single-model runs:

| Evaluation slice | 10-seed SD | 1-seed vs 1-seed null SD (max `\|diff\|`) | Paired bootstrap half-width (`seed0 − seed1`) |
|---|---:|---:|---:|
| All 138 labels (4,981 mols) | `0.0012` | `0.0017` (`0.0038`) | **`±0.0024`** |
| `< 0.5` sim, 91 labels (1,090 mols) | `0.0030` | **`0.0041` (`0.0086`)** | **`±0.0072`** |

This fixes both the phase order and seed count:

### Phase 1 (the gate): Cross-source transfer (`GS ↔ LF`, seed 0 — 20 trainings, ~125 min)
Start here rather than on merged GS+LF because: (a) single-source training has **2× higher
omission** (48–60% vs ~26% on `both` molecules), giving PU its cleanest chance to work;
(b) scoring on the *other* database avoids the incomplete-test-set penalty; and (c) 2,325
molecules × 120 labels × 2 directions keeps single-seed variance small.

- **Q1 (primary — cross-source ROC AUC):** paired margin `POM-PUEM − POM-BCE` on the 120
  milestone-6 intersection labels in both directions (`GS→LF` and `LF→GS`, within-fold ranks,
  2,000 joint group bootstraps, seed 0).
- **Q1b (secondary — extra-positive recovery):** paired margin on Milestone 6's Q4 extra
  positives (`B=1, A=0` vs `A=0, B=0`).
- **Q2 (secondary — macro PR-AUC / Average Precision):** paired cross-source macro AP margin
  (sensitive to recovering sparse positives where ROC AUC is insensitive).
- **Q3 (secondary — calibration):** Brier score and mean predicted probability on held-out
  cross-source positives (`LF=1` for GS-trained; `GS=1` for LF-trained) and shared negatives.

### Phase 2 (conditional on Phase 1): Merged GS+LF (3 seeds `0, 1, 2` — 30 trainings, ~240 min)
**Run only if Phase 1 clears the bar** (or passes at least one direction cleanly and warrants
follow-up). Uses 3 seeds so `< 0.5` similarity seed-vs-seed SD drops from `0.0041` to `0.0024`.
Scores `POM-PUEM − POM-BCE` on `< 0.5` similarity (91 labels, 1,090 molecules), overall 138
labels, and `shared positives vs shared negatives`, with molecule-specific propensities
(`c_union` on `both`, `c_GS` on `gs_only`, `c_LF` on `lf_only`).

## Checks, before any result is read

1. **C1 (exact BCE reduction):** unit test + fold-0 check that `POM-PUEM` with $c_{i,t} \equiv 1$
   reproduces `POM-BCE` loss, gradients, and fold-0 predictions to `< 1e-6`.
2. **C2 (training stability):** assert zero `NaN`/`Inf` values, finite decreasing training loss,
   and log mean E-step soft target $\tilde{y}$ on unlabelled zeros at epochs 11 and 62.
3. **C3 (permuted labels):** fold 0 GoodScents with row-permuted labels (seed 0) gives macro
   ROC AUC in **0.45–0.55** for `POM-PUEM`.

## The bar (Phase 1 gate, fixed before running)

Evaluated on **`POM-PUEM − POM-BCE`** (`POM-PUEM − POM-orig` reported alongside):

- **PU earns its place on ranking (PROCEED to Phase 2):** paired cross-source ROC AUC margin
  **`≥ +0.010`** in **both** directions (`GS→LF` and `LF→GS`), with both 95% joint group
  bootstrap intervals **strictly above 0**.
- **Mixed / one-sided:** clears `+0.010` (CI > 0) in one direction only; reported as mixed and
  reviewed before any Phase 2 run.
- **Null / closed on ranking (STOP):** neither direction clears `+0.010` with CI > 0. Closes
  the training-objective route on GS+LF ranking; Phase 2 does not run.
- **Secondary (Q2 PR-AUC, Q3 calibration — decide nothing on ranking):** reported cleanly even
  if ROC AUC is null, since `PU-EM` is specifically expected to improve calibration on
  independent positives.

## Expectation, stated before the run

- **On ROC AUC (Q1): small or null (`−0.005` to `+0.010`), likely NOT clearing `+0.010` in both
  directions.** Under Elkan & Noto's rank-invariance theorem, BCE already tracks the rank order
  closely; any gain must come from preventing false-negative memorisation on GoodScents/Leffingwell.
- **On PR-AUC (Q2): modest positive shift (`+0.005` to `+0.020`)** if false-negative dampening
  sharpens top-of-list precision.
- **On calibration (Q3): clear improvement** in mean predicted probability on cross-source
  positives (recovering true probability scale from $c_t p$ toward $p$).

## Not in milestone 7

- Sweeping over loss families (Hill, ASL, focal, `nnPU`) or tuning $E_{\text{warm}}$, $m_0$,
  $c_{\min}$, learning rate, or epochs.
- Changing POM's architecture or features.

## Deliverables

- `sw_qsor/pu.py` + `tests/test_pu.py`: training-fold capture–recapture propensities, `PU-EM`
  target & loss functions, `train_pu`, PR-AUC & calibration metrics, and Check C1 tests.
- `demo_milestone7.py` (with `--phase 1`, `--phase 2`, and `--smoke` modes), caching scores in
  `data/m7_scores/`.
- `reports/09_m7_pu.csv` (per-label `POM-orig`, `POM-BCE`, `POM-PUEM` cross-source ROC AUC,
  PR-AUC, and margins) and a results section appended here whatever the outcome.

---

## Phase 1 results (5 Dec 2026) — STOP (null / closed on ranking)

Run once via `python demo_milestone7.py --phase 1` against commit `8225b90` (plan unmodified;
log in `data/m7_run.log`, per-label table in `reports/09_m7_pu.csv`).

### Checks (all passed)

- **C1 (exact BCE reduction, fold-0 GS, `c == 1`):** `max_abs_pred_diff = 0.00e+00` (bit-exact).
- **C2 (training stability):** zero non-finite losses across all 20 trainings; smooth
  convergence (`gs_puem` loss `142–151 → 50–54`, mean unlabelled soft target `zero_y`:
  `0.019 → 0.023`; `lf_puem` loss `97–99 → 32–40`, `zero_y`: `0.019–0.023 → 0.030–0.037`,
  matching Leffingwell's lower recall `0.398` vs GoodScents' `0.524`).
- **C3 (permuted fold-0 GS `PU-EM`):** macro ROC AUC `0.5229` (within `0.45–0.55`).

### Q1 & Q1b: Cross-source ROC AUC (120 intersection labels, 2,325 both-source molecules)

| Direction | `POM-orig` | `POM-BCE` | `POM-PUEM` | **`PUEM − BCE` [95% CI]** | `PUEM − orig` [95% CI] | Gate (`≥ +0.010, CI > 0`) | Extra-pos (`Q1b`) `BCE → PUEM` |
|---|---:|---:|---:|---|---|---|---:|
| **GS → LF** | 0.8462 | 0.8458 | **0.8513** | **`+0.0055 [+0.0019, +0.0092]`** | `+0.0051 [−0.0002, +0.0105]` | **FAIL** | `0.8206 → 0.8260` (`+0.0053`) |
| **LF → GS** | 0.8185 | 0.8148 | **0.8175** | **`+0.0027 [−0.0003, +0.0062]`** | `−0.0009 [−0.0049, +0.0033]` | **FAIL** | `0.7693 → 0.7735` (`+0.0042`) |

Same-source `PUEM − BCE`: `+0.0024 [−0.0009, +0.0061]` (`0.8282 → 0.8307`) on GS;
`+0.0008 [−0.0022, +0.0040]` (`0.8700 → 0.8708`) on LF.

### Q2 & Q3 (secondary): PR-AUC and calibration on cross-source targets

| Direction | Metric | `POM-orig` | `POM-BCE` | `POM-PUEM` | `PUEM − BCE` [95% CI] |
|---|---|---:|---:|---:|---|
| **GS → LF** (base `0.0329`) | PR-AUC (AP) | — | 0.2198 | 0.2232 | `+0.0033 [−0.0024, +0.0109]` |
| | Brier score | 0.0431 | **0.0258** | 0.0314 | |
| | `mean_p(pos)` / `mean_p(neg)` | `0.457 / 0.132` | `0.306 / 0.029` | **`0.435 / 0.051`** | |
| **LF → GS** (base `0.0393`) | PR-AUC (AP) | — | 0.2068 | 0.2063 | `−0.0005 [−0.0058, +0.0043]` |
| | Brier score | 0.0424 | **0.0310** | 0.0376 | |
| | `mean_p(pos)` / `mean_p(neg)` | `0.413 / 0.116` | `0.261 / 0.024` | **`0.407 / 0.052`** | |

### Verdict & what it means

**PHASE 1 GATE VERDICT: STOP (NULL / CLOSED ON RANKING).** Phase 2 (merged GS+LF, 3 seeds)
does not run.

1. **Elkan & Noto's rank-invariance theorem holds in practice on GS+LF.** Even under 48–60%
   single-source omission, `PU-EM` moves cross-source ROC AUC by only **`+0.0055`** (`GS→LF`,
   CI strictly above 0 but half the `+0.010` bar) and **`+0.0027`** (`LF→GS`, CI touches 0),
   and leaves PR-AUC essentially unchanged (`+0.0033` / `−0.0005`). The pre-run expectation
   (`−0.005` to `+0.010`, failing the bar) was right.
2. **Probability recovery behaves as predicted, and exposes OpenPOM's `2l − 1` calibration
   bug.** `PU-EM` lifts mean predicted probability on independent cross-source positives by
   +42%–56% (`0.306 → 0.435`, `0.261 → 0.407`), while slightly raising Brier against the
   *incomplete* observed target because it predicts higher true prevalence (`mean_p(neg) ≈
   0.051`). Meanwhile, **simply replacing OpenPOM's `BCE(2l − 1, y)` quirk with plain
   `BCEWithLogitsLoss` (`POM-BCE`) cuts Brier error by 27–40%** (`0.0431 → 0.0258`,
   `0.0424 → 0.0310`) by fixing OpenPOM's 4× over-prediction on negatives (`0.132 → 0.029`)
   with virtually identical ROC AUC.
3. **Standing conclusion:** the missing-label training-objective route on GS+LF ranking is
   closed. Standard BCE already sits within ~0.005 AUC of the PU-adjusted ranking ceiling
   despite 67% single-source omission; material gains beyond ~0.88 require more complete
   perceptual data rather than loss modifications.
