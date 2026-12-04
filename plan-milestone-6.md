# Plan: milestone 6, the ceiling — how well can these labels be predicted at all?

**Fixed 4 Dec 2026, before the run (committed before any model runs).** The dataset
statistics below are model-free, the same category as milestone 1's counting.

## Why this comes now

Rule 2 made the project measure the **floor** before every result, and that discipline has
worked. Nothing in five milestones measures the **ceiling**. Milestone 4 scored 0.881 macro
AUC (10-model ensemble; single-model mean 0.866) and we cannot say whether that is
near-perfect or mediocre, because we have never established how much of GS+LF's labelling is
determined by structure at all.

Three model-free measurements say the ceiling is the binding question:

1. **Two-thirds of the positive labels come from one source only.** On the **2,325 molecules
   described by both** GoodScents and Leffingwell, the union holds 15,509 positive
   (molecule, label) cells, and **only 5,149 of them (33.2%) are asserted by both sources**.
2. **One source recovers about half the other's positives.** Over the 98 shared labels with
   ≥ 20 Leffingwell positives among those molecules, GoodScents' label predicts Leffingwell's
   with median balanced accuracy **0.749**: median sensitivity **0.527**, median specificity
   0.985. Negatives are easy because labels are sparse; positives are not.
3. **The merged file is the union.** Measured: GS+LF contains 15,478 of the 15,509 union cells
   and nothing outside it (the 31-cell difference arises from upstream curation/isomer
   collapsing: collapsing `IsomericSMILES` by connectivity merges 291 differing-label
   isomer/duplicate groups in GoodScents and 89 in Leffingwell). So the target every model in
   this project has been scored against is a union of two sources that agree on a third of what
   they assert.

A model trained and scored on that union may be learning two annotation conventions as much as
odour. Nobody, here or in the published work, has measured how much.

## A second thing the measurements exposed

**Molecules described by both sources carry about twice as many labels**: 6.67 on average in
the merged file, against 3.14 for GoodScents-only and 3.56 for Leffingwell-only molecules.
Source membership is an annotation fact, not a chemical one. If it is predictable from
structure — because the two databases emphasise different chemistry — then part of every
per-label AUC in this project, and in the published work, could be a model learning *which
database would list this molecule*.

Model-free counts also show that **both-source and single-source molecules differ strongly in
familiarity and molecular weight** under rule-3 folds:

| Stratum | Molecules | Median NN sim | Frac `nn < 0.5` | Median MW | Mean labels |
|---|---:|---:|---:|---:|---:|
| Both sources | 2,325 | 0.607 | **14.0%** | 158.3 | 6.67 |
| Single source (pooled) | 2,656 | 0.565 | **28.8%** | 182.3 | 3.31 |
| GoodScents only | 1,593 | 0.541 | **36.2%** | 187.3 | 3.14 |
| Leffingwell only | 1,063 | 0.594 | **17.8%** | 170.3 | 3.56 |

Because single-source molecules are more than twice as likely to be unfamiliar (`nn < 0.5`) and
carry higher false-negative contamination (one source's omissions rather than the union of two),
simply comparing AUC on both-source vs single-source molecules conflates annotation density
with chemical difficulty and label completeness. Q2 below is designed to separate these.

## Questions

- **Q1 (primary), the cross-source ceiling.** Train on one source's labels; score the same
  held-out molecules against (a) that source's labels and (b) the other source's. How much
  of the apparent accuracy survives an independent annotation of the same molecule?
- **Q2 (primary), the membership artefact.** Is "described by both sources" predictable from
  structure, what macro AUC does a pure membership predictor achieve across odour labels, and
  does pooling across source strata inflate milestone 4's macro AUC relative to within-stratum
  scoring?
- **Q3 (secondary), where the ceiling bites.** Is the gap in Q1 uniform across labels, or
  concentrated in the ones milestone 3 called quality words?
- **Q4 (primary), is the ceiling subjectivity or incompleteness?** When the two sources
  disagree, is it because they perceive/define differently, or because one simply did not
  mention a descriptor the other did? These have opposite consequences and the data can
  separate them.

## Data

OpenPOM's per-source files at the pinned commit `5434c4b`, already fetched
(`sw_qsor.datasets.load_openpom_source`), deduplicated by InChIKey connectivity block via
`collapse_duplicates` (ORing labels across stereoisomers/duplicates, matching `gslf_experiment`):

| | Molecules |
|---|---|
| GoodScents | 3,918 |
| Leffingwell | 3,388 |
| **Both** | **2,325** |
| GoodScents only | 1,593 |
| Leffingwell only | 1,063 |
| Merged GS+LF | 4,981 |

Labels: the **137** shared by both vocabularies (Leffingwell lacks `cortex`).

**Fixed label eligibility for Q1:** on the 2,325 both-source molecules, GoodScents has 133
labels with ≥ 10 positives and Leffingwell has 121. To keep same-source and cross-source
strictly paired on identical labels, Q1 scores the **120-label intersection** (≥ 10 positives
in *both* GoodScents and Leffingwell on the 2,325 both-source molecules).

**Measured fold-level edge cases:**
- Both-source molecules per rule-3 fold: `[490, 480, 467, 422, 466]`.
- Among the 120 Q1 labels, 4/600 (GoodScents) and 14/600 (Leffingwell) `(label, fold)` cells
  have 0 positives. Pooled scoring therefore uses `within_fold_ranks` (per `sw_qsor.evaluate`)
  so fold offsets are removed before pooling.
- In Leffingwell training fold 4, `weedy` has 0 positives (`imbalance_weights` gives weight 0.0
  without error; `weedy` is excluded by the 120-label intersection).
- Training sets are smaller than merged GS+LF (GoodScents ~3,134/fold, Leffingwell ~2,710/fold
  vs merged ~3,985/fold). `TrainConfig` is kept fixed to milestone 4's settings (`epochs=62`,
  `decay_steps=640`, so the LR step lands later in epoch terms on single-source runs).

## Q1: the cross-source ceiling

**Design.** Rule-3 groups and 5 folds over all 4,981 molecules, identical to milestones 3–5.

For each source A in `{GoodScents, Leffingwell}` and each fold:
- Train a single POM model (milestone 4 settings, `sw_qsor.pom`, **seed 0**) on **A's labels**
  (137 shared labels) for A's molecules that are **not in the test fold** (because whole rule-3
  groups go to folds, no training molecule shares a rule-3 group with the test fold).
- Score the test-fold molecules **that are in both sources** twice: against A's labels
  (`same-source`) and against the other source's labels (`cross-source`).

Both scorings use the identical score matrix, identical molecules, identical folds and the
identical **120-label intersection**. Only the answer key changes, so the gap isolates
annotation source from everything else. Running **both directions** is mandatory: GoodScents
has more positives than Leffingwell (11,373 vs 9,285), so prevalence asymmetry alone shifts
one direction up and the other down.

**Reported:** macro AUC over the 120 intersection labels — both per-fold mean and pooled via
`within_fold_ranks` — for same-source and cross-source in both directions, with 2,000 joint
group bootstraps (seed 0) on the paired same-minus-cross difference (using within-fold-ranked
pooled scores, so all 120 labels are scored without per-fold dropouts). Also the chemistry-free
floor (`F-MW`) under each answer key.

**Scope caveat:** the 2,325 both-source molecules are the more familiar half of GS+LF
(`14.0%` below 0.5 similarity vs `28.8%` for single-source), so Q1 estimates the cross-source
ceiling on the more favourable half of the dataset.

## Q2: the membership artefact

Four complementary measurements, reusing milestone 4's committed POM out-of-fold ensemble
scores (`data/m4_scores/pom_fold{f}_seed{0..9}.npy`, nothing retrained for POM):

1. **Is membership learnable?** Predict "in both sources" (2,325 of 4,981) from structure with
   RF-Morgan under the same rule-3 folds, against the `F-MW` floor. Report per-fold mean AUC.
2. **Membership-only floor across odour labels.** Take the out-of-fold predicted membership
   probability $\hat{P}(\text{in both} \mid x)$ from (1) as a *single label-agnostic score* for
   all 112 milestone-3 labels (and all 138 labels), and compute its macro AUC against the merged
   GS+LF labels. This directly measures how much odour AUC is available from knowing *which
   databases list a molecule* with zero odour training.
3. **Pooled vs within-stratum inflation (the clean artefact test).** Using milestone 4's
   within-fold-ranked POM scores, compare **pooled macro AUC** over all 4,981 molecules against
   the **size-weighted average of within-stratum macro AUCs** (`both`, `gs_only`, `lf_only`,
   scored over labels with ≥ 10 positives in every stratum). If POM exploits learnable
   membership to inflate its headline, pooled AUC will exceed the within-stratum average.
4. **Descriptive stratum breakdown, distance-matched.** Report milestone 4's POM macro AUC
   separately on `both` vs `single`, overall and **within matched NN-similarity bins**
   (`< 0.5` and `0.5–0.7`), alongside `F-MW`, so the familiarity confound (14% vs 29% `< 0.5`)
   is visible rather than hidden.

**Stated now:** Q2 can only qualify milestone 4's absolute AUC, never retract its verdict.
Milestone 4's verdict was a *margin over lookup and over a floor* measured on the same
molecules, so an artefact shared by every comparator does not create a margin.

## Q3: where the ceiling bites

The Q1 same-minus-cross gap per label (both directions and their average), against the label's
total positives and against milestone 4's fixed label categories (`chemical` / `quality` /
`source`). Reported with the same 2,000-draw joint group bootstrap. Descriptive, no threshold.

## Q4: subjectivity or incompleteness?

**Why Q1 and Q4 must be read jointly.** Under *random* positive omission (MCAR incompleteness:
each source independently records a fraction $\alpha$ of true positives and no false
positives), an optimal model loses very little ROC AUC on sparse labels (measured theoretical
median drop vs *perfect* labels across the 120 labels at observed recalls is only **0.012**;
mean **0.020**), and **same-source minus cross-source cancels to ~0 across both directions**.
Therefore:

| Q1 same−cross gap (both directions) | Q4 extra-positive AUC | Interpretation |
|---|---|---|
| Small (< 0.02 or opposite signs) | High (≥ 0.65, above floor) | **Pure random incompleteness:** both sources sample the same chemical signal noisily. |
| Large (≥ 0.05 in both directions) | High (≥ 0.65, above floor) | **Structured omission + source conventions:** sources share the core odour signal (A's model still ranks B's omitted positives well above negatives), while each also follows systematic source-specific habits. |
| Large (≥ 0.05 in both directions) | Low (≤ 0.55 or overlaps floor) | **Genuine disagreement / subjectivity:** A's silence is informative; A's model cannot separate B's extra positives from negatives. |

**The test.** Reuses Q1's models without extra training. For each label on the 2,325
both-source molecules, partition cells into:

- **A-positives** (`A = 1`) — and its subset **shared positives** (`A = 1, B = 1`)
- **extra positives** (`B = 1, A = 0`) — **the question**
- **shared negatives** (`A = 0, B = 0`)

Using within-fold-ranked scores from the model trained on A, compute the macro AUC separating
**extra positives from shared negatives**, over labels with ≥ 10 extra positives (**99** labels
for `GS→LF extra`, **126** for `LF→GS extra`, **97** in both), with 2,000 joint group
bootstraps (seed 0) in both directions. Report **`F-MW`** on the exact same contrast, and
report **`AUC(A-positives vs shared negatives)`** and **`AUC(shared positives vs shared
negatives)`** alongside so the extra-positive AUC has a direct upper-bound scale.

**Reading, fixed in advance:**
- **Incompleteness dominates:** extra-positive AUC **≥ 0.65** in both directions with both 95%
  intervals above `F-MW`'s.
- **Subjectivity dominates:** extra-positive AUC **≤ 0.55** in either direction, or its
  interval overlaps `F-MW`'s.
- **Between:** reported as a mixture, with the numbers and the ratio to `AUC(A=1 vs shared-0)`.

**Caveat, stated now.** A high extra-positive AUC is also consistent with the two sources
sharing a convention that a model can learn, rather than with either being perceptually right.
The test separates *predictable omission* from *genuine disagreement*; confirming perceptual
ground truth requires panel data.

**What follows if incompleteness dominates:** positive-unlabelled (PU) training becomes the
recommended next experiment, as its own pre-registered milestone.

## Checks, before anything is read

1. **C1, reproduction (single-model seed 0, fold 0).** Trained on fold 0's merged 138 GS+LF
   training set with seed 0 through the exact same training helper, the code must reproduce
   milestone 4's `data/m4_scores/pom_fold0_seed0.npy` fold-0 macro AUC to within **0.005**
   (and report max absolute prediction difference, verifying determinism and identical code
   paths without duplicating all 5 folds of milestone 4).
2. **C2, permuted labels.** One fold (fold 0, GoodScents) with training labels row-permuted
   (seed 0) must give macro AUC in **0.45–0.55**.
3. **C3, answer-key independence.** Same-source and cross-source scorings must receive the
   exact same score array object (`assert scores_same is scores_cross`), so no gap can arise
   from code-path differences.

## The bar

Q1 and Q4 are descriptive; what is fixed in advance is how they will be read:

- **Q1 — ceiling well below current scores:** same-minus-cross gap **> 0.05 in both
  directions**, with both 95% bootstrap intervals excluding 0.
- **Q1 — ceiling close to current scores:** gap **< 0.02** in both directions, or intervals
  including 0 (or opposite signs cancelling near 0).
- **Q1 — between / asymmetric:** reported as such, with both directional numbers.
- **Q2 — learnable membership:** RF-Morgan predicts `in_both` at **≥ 0.70 AUC** above `F-MW`.
- **Q2 — artefact inflation:** pooled macro AUC exceeds the weighted within-stratum average by
  **> 0.02**, OR the membership-only floor exceeds **0.55** macro AUC across the 112 odour labels.
- **Q4:** thresholds above (≥ 0.65 vs ≤ 0.55, above `F-MW`, scaled against `A=1 vs shared-0`).

## Expectation, stated before the run

- **Q4:** incompleteness contributes substantially, with extra-positive AUC around **0.70–0.78**
  (clearly above `F-MW`, though below `A=1 vs shared-0`).
- **Q1:** **smaller gap than the naïve κ suggests (around 0.02–0.05)** — because pure random
  incompleteness cancels across directions, any gap above 0.02 in both directions reflects
  genuine source-specific annotation habits, not merely the 50% recall rate.
- **Q2:** membership is learnable (≥ 0.70 AUC, since GoodScents and Leffingwell differ in MW
  and chemical coverage), and `both` will outscore `single` largely because `single` is more
  unfamiliar; **pooled-vs-within-stratum inflation** will be modest (≤ 0.02).

## Not in milestone 6

- New architectures, tuning, or changes to POM's settings.
- Arctander (vocabulary covers 66 labels, and the post-hoc compilation check in
  `plan-milestone-3.md` shows strong Arctander → Leffingwell editorial lineage).
- Any attempt to correct or PU-retrain on the labels.

## Deliverables

- `sw_qsor/ceiling.py` + `tests/test_ceiling.py`: dataset alignment, Q1/Q2/Q3/Q4 metrics, C3
  assertion.
- `demo_milestone6.py` (with `--smoke` mode for fast verification without touching real cache);
  POM models cached per source and fold (`data/m6_scores/`, 10 source trainings + C1/C2, ~90–100
  minutes at milestone 4's measured rate).
- `reports/08_m6_ceiling.csv` (per label: same-source, cross-source, gap in both directions,
  extra positives, extra-positive AUC, A-positive reference AUC, category) and a results section
  appended here whatever the outcome.

## Review points (resolved in this revision)

1. **Q1 thresholds & both directions:** both directions retained as mandatory; the 0.05 / 0.02
   bands now require consistency across directions so prevalence asymmetry cannot mimic a drop.
2. **Both-source subset bias:** quantified model-free (`14.0%` vs `28.8%` `< 0.5` NN sim) and
   stated explicitly as an upper-bound caveat.
3. **Label pairing & fold sparsity:** fixed to the 120-label intersection (≥ 10 positives in
   both sources) with `within_fold_ranks` for pooled scoring.
4. **Q2 design:** replaced unconfounded `both vs single` with pooled-minus-within-stratum
   inflation, a membership-only odour floor, and NN-bin-matched `both vs single`.
5. **C1 target bug fixed:** single seed-0 POM reproduces milestone 4's single-model seed-0
   (~0.866), not the 10-model ensemble's 0.8810.

---

## Results (4 Dec 2026)

Run once via `python demo_milestone6.py` against commit `5bb9274` (plan unmodified; log in
`data/m6_run.log`, per-label table in `reports/08_m6_ceiling.csv`).

### Checks (all passed)

- **C1 (single-model seed-0 reproduction, fold 0):** `0.8641` vs M4 `pom_fold0_seed0.npy`
  `0.8641` (`diff +0.0000`, `max_abs_pred_diff = 0.00e+00`, bit-exact).
- **C2 (permuted fold-0 GoodScents):** `0.5063` (within `0.45–0.55`).
- **C3 (answer-key independence):** verified by object-identity assertion inside
  `q1_ceiling_stats`.

### Q1: Cross-source ceiling (120 intersection labels, 2,325 both-source molecules)

| Direction | Model | Same-source (pooled) | Cross-source (pooled) | Paired gap [95% group CI] | Fold mean (same → cross) |
|---|---|---:|---:|---|---|
| **Train GS → score GS vs LF** | **POM** | 0.8332 | **0.8462** | **−0.0130 [−0.0226, −0.0043]** | 0.8309 → 0.8466 |
| Train GS → score GS vs LF | F-MW | 0.6490 | 0.6522 | −0.0033 [−0.0130, +0.0065] | — |
| **Train LF → score LF vs GS** | **POM** | 0.8716 | **0.8185** | **+0.0532 [+0.0456, +0.0620]** | 0.8706 → 0.8187 |
| Train LF → score LF vs GS | F-MW | 0.6681 | 0.6286 | +0.0395 [+0.0297, +0.0488] | — |

**Reading per pre-registered bar:** **asymmetric / close to current scores on average**
(opposite signs across directions: `−0.0130` GS→LF, `+0.0532` LF→GS; mean `+0.0201`).
Running both directions alongside `F-MW` is what made this legible:

- **A GoodScents-trained POM scores *higher* on Leffingwell's independent labels (`0.8462`)
  than on GoodScents' own labels (`0.8332`).**
- Holding the **answer key fixed**, cross-source transfer loses only **`0.015–0.025` AUC**:
  scoring against LF gives `0.8716` (train LF) vs `0.8462` (train GS); scoring against GS
  gives `0.8332` (train GS) vs `0.8185` (train LF).
- Even the chemistry-free floor `F-MW` shows a `+0.0395` gap in the `LF→GS` direction,
  showing that **Leffingwell's labels are systematically cleaner / more structure-determined
  than GoodScents'**, not that the two sources disagree on what molecules smell like.

### Q2: Membership artefact

| Measurement | Result | Bar | Reading |
|---|---|---|---|
| **Q2.1** Predict `in_both` (RF-Morgan vs F-MW) | **0.7002** (folds 0.672–0.732) vs 0.6112 | ≥ 0.70 | **Learnable** (just clears bar) |
| **Q2.2** Membership-only floor (112 / 138 labels) | **0.5492** (pooled 0.5466) / 0.5423 | > 0.55 | **Below inflation bar** |
| **Q2.3** Pooled vs within-stratum (58 labels) | pooled `0.8690` vs within `0.8615` (**`+0.0075`**) | > 0.02 | **No meaningful inflation** |
| — Within-stratum breakdown | `both` `0.8623`, `gs_only` `0.8394`, **`lf_only` `0.8932`** | — | LF cleanliness drives stratum gap |
| **Q2.4** Distance-matched `both` vs `single` (all, 126 labels) | `0.8705` vs `0.8796` (`−0.0090`) | — | `single` slightly higher |
| **Q2.4** Distance-matched `nn < 0.5` (45 labels) | `0.8413` vs `0.8413` (**`0.0000`**) | — | **Exact zero gap far out** |
| **Q2.4** Distance-matched `nn 0.5–0.7` (113 labels) | `0.8682` vs `0.8866` (`−0.0184`) | — | `lf_only` lifts `single` |

**Reading:** database membership is weakly learnable from structure (`0.7002`), **but it does
not inflate milestone 4's headline AUC** (`+0.0075` pooled-vs-within-stratum inflation;
`0.0000` difference below 0.5 similarity; membership-only floor `0.5492`).

### Q3: Where the ceiling bites (120 intersection labels)

- Correlation with total positives: `Spearman rho = −0.031 (p = 0.733)` — frequency does not
  drive the gap.
- By milestone 4's fixed categories (average of both directional gaps):
  - **`quality` (12 labels):** mean **`+0.0535`**, median **`+0.0538`** (3× larger than the
    others).
  - `chemical` (14 labels): mean `+0.0206`, median `+0.0157`.
  - `source` (94 labels): mean `+0.0157`, median `+0.0110`.
- Only **7 of 120 labels** exceed `+0.05` gap in both directions (`aromatic`, `bitter`,
  `black currant`, `celery`, `ketonic`, `metallic`, `ripe`). The sharpest genuine
  disagreements are **`aromatic`** (`gs_cross = 0.4964`, `lf_cross = 0.5394`, Q4 extra AUCs
  `0.520 / 0.589`) and **`metallic`** (`lf_cross = 0.5313`, Q4 extra AUCs `0.569 / 0.518`),
  where the two sources use the word differently.

### Q4: Subjectivity or incompleteness?

| Direction | Eligible labels | POM extra-positive AUC [95% CI] | F-MW extra AUC [95% CI] | A-pos ref (`A=1` vs shared 0) | Shared-pos ref (`A=B=1` vs shared 0) |
|---|---:|---|---|---|---|
| **Train GS → LF extra** | 99 | **0.8232 [0.8115, 0.8327]** | 0.6308 [0.6168, 0.6437] | 0.8336 | 0.8801 |
| **Train LF → GS extra** | 126 | **0.7729 [0.7622, 0.7809]** | 0.5933 [0.5820, 0.6037] | 0.8658 | 0.8800 |

**Reading per pre-registered bar: INCOMPLETENESS OVERWHELMINGLY DOMINATES.** Both directions
land far above the `0.65` bar and `+0.18–0.19` above `F-MW`:

- A GoodScents-trained POM ranks **Leffingwell's unmentioned positives (`LF=1, GS=0`) at
  `0.8232` — 98.8% of its own `0.8336` AUC on GoodScents' own positives**, even though those
  molecules were treated as negatives in GoodScents' annotation.
- A Leffingwell-trained POM ranks GoodScents' extra positives at `0.7729` (89.3% of its
  `0.8658` A-positive reference).
- On **shared positives vs shared negatives**, single-model POM hits **`0.880` in both
  directions** (`0.8801` and `0.8800`).

### What it means (and next step)

1. **Milestone 4's `0.881` is real, not an annotation or membership artefact.** Cross-source
   transfer loses only `0.015–0.025` AUC on a fixed answer key, pooled-vs-stratum membership
   inflation is only `+0.0075`, and `both` vs `single` below 0.5 similarity is `0.0000`.
2. **The low raw agreement between GoodScents and Leffingwell (33% shared positive cells) is
   overwhelmingly incomplete annotation, not perceptual subjectivity.** Both databases record
   a partial subset of a shared chemical odour signal; genuine semantic disagreement is
   confined to a handful of quality/ambiguous words (`aromatic`, `metallic`).
3. **Recommended next milestone (pre-registered separately):** positive-unlabelled (PU)
   training — treating unmentioned zeros as unlabelled rather than hard negatives, and testing
   whether PU loss improves cross-source and distant-molecule generalisation over standard
   binary cross-entropy on the same rule-3 splits.
