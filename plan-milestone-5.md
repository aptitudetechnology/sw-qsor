# Plan: milestone 5, does a learned odour representation help sw-enose's receptors?

**Fixed 18 Nov 2026, before the run.** Changes after this commit are a new plan, not edits to
this one. Nothing below has been run. Counts of
sw-enose's receptors, molecules, groups and folds were recomputed here from its data rather
than taken from its notes, and are marked "measured here". sw-enose's own *model results* are
cited from its notes and reports and have not been re-run.

This milestone exists to deliver something to sw-enose, so it starts from sw-enose's
constraints rather than sw-qsor's interests.

## What sw-enose needs, and what it does not

sw-enose is blocked by missing receptor binding data. It closed three routes to predicting it,
each against a bar fixed in advance, and later a fourth: per-receptor neighbour lookup on
fingerprints, which also failed (−0.034 below its floor, 0 of 5 folds).

**Its constraint is labels, not features** (confirmed here from
`sw-enose/data/m2or/repo/M2OR_20230428.csv`): of 1,020 receptors, **719 have no known agonist
at all**, and only **59 have ≥ 5 positives**. No representation helps a target with no
positives. So milestone 5 cannot supply sw-enose's missing data, and does not try.

What it can do is test one question cleanly, on the only part of the data where any
representation could matter:

> **Does sw-qsor's learned odour representation predict receptor responses better than
> sw-enose's 20 interpretable descriptors, on the 59 receptors that have enough positives to
> learn from?**

Milestone 4 is the reason to ask. The POM graph network beat similarity lookup on molecules
unlike its training set (+0.081 [+0.069, +0.093] below 0.5 similarity), which no
fingerprint model in milestones 2–3 managed. It is the first representation here shown to carry
transferable structure–percept information.

## The 59 receptors, measured here

| | |
|---|---|
| Receptors with ≥ 5 positives | **59** (of 1,020) |
| Screened pairs among them | 2,730 |
| Positives among them | 517 (18.9%) |
| Molecules screened per receptor | median 45 (range 8–111) |
| Positives per receptor | median 7 (range 5–34) |
| Receptors with ≥ 5 positives **and** ≥ 5 negatives | 57 |
| Receptors with ≥ 10 positives | 14 |

With a median of 7 positives spread over 5 folds, **per-receptor per-fold AUC is not
measurable**. Scoring is therefore pooled over the 59 receptors' pairs within each fold, as
sw-enose's own M2OR demos do, and never pooled across folds (`evaluate.within_fold_ranks`).

## Molecules and split

The 180 M2OR odorants, all with committed structures. Measured here:

- Rule-3 groups at Tanimoto ≥ 0.70: **115 groups, largest 10 molecules (6%)**, giving 5 folds
  of exactly **36 molecules** each. This replaces the Murcko split sw-enose used, whose folds
  were 7 / 11 / 42 / 3 / 117 (`sw-enose/reports/sw-qsor-audit-m2or-splits.md`).
- Pairs per fold for the 59 receptors: 522 / 325 / 481 / 665 / 737, with **69 / 123 / 126 /
  112 / 87 positives**. Every fold is scoreable.
- **No molecule among the 180 is bondless**, so POM's hard limit (`plan-milestone-4.md`, D1b)
  does not bite here. Three have ≤ 5 fingerprint bits.

## The leakage that must be controlled, and how

**163 of the 180 molecules are inside GS+LF** (measured; about 32 of each 36-molecule fold). A
POM model trained on all of GS+LF has therefore seen most test molecules *with their percept
labels*. That is not receptor-label leakage, and the embedding never sees M2OR at all. But it
would make the comparison against descriptors unfair in a specific way: descriptors are
computed from structure with no fitting, while the embedding would have been fitted knowing the
test molecules' percepts.

So two embedding variants, and the **primary one is the clean one**:

| Name | How the POM model is trained | Role |
|---|---|---|
| **E-held** | Per receptor fold, on GS+LF **minus** every molecule sharing a rule-3 group with a test-fold molecule. 5 models, seed 0. | **primary** |
| E-all | Once on all of GS+LF, seed 0. Matches what a practitioner would download. | secondary, reported |

**Groups are computed over the union** of GS+LF and the 180 M2OR molecules, deduplicated by
connectivity key (4,998 distinct molecules, measured here), so a GS+LF molecule similar to a
test molecule is excluded too, not merely an identical one. Measured here, E-held drops little
training data: **275 / 80 / 61 / 92 / 78 GS+LF molecules for folds 0–4** (1.2–5.5%), leaving
4,706–4,920 to train on. POM settings are milestone 4's, unchanged (`sw_qsor/pom.py`, 62
epochs, 12 threads, deterministic).

**Cost**, from milestone 4's measured 8 min 50 s per POM model: 5 E-held models plus 1 E-all,
about **55 minutes**, plus minutes for the gradient-boosting fits and the permuted-label check.
Well under an hour, so nothing here needs trimming.

## Representations compared

All share one learner and one receptor term, so only the molecular representation differs.

| Name | Molecular features | Dimensions |
|---|---|---|
| **R0** (floor) | none | — |
| **D** | sw-enose's 20 descriptors (`sw_enose/chem.py`, copied, not imported) | 20 |
| **E-held**, **E-all** | POM embedding | 256 |
| **E-20** | first 20 principal components of the POM embedding, fitted on training molecules only | 20 |

- **Receptor term:** the receptor's smoothed training-fold response rate, exactly as
  `sw-enose/demo_m2or_chem.py` computes it (prior × 5 pseudo-counts). R0 is that term alone,
  which is sw-enose's established chemistry-free floor.
- **Learner:** `HistGradientBoostingClassifier(random_state=0)`, sw-enose's best-performing
  choice, with no tuning.
- **Agonist-profile variant:** sw-enose's third model added, per receptor, the mean feature
  vector of the molecules it responded to in the training fold, plus dot product, distance and
  cosine against the test molecule. It was the natural form of the hypothesis there, so it is
  run for **D** and for **E-held** alike. Reported separately, not merged into the primary
  comparison.
- **E-20 exists to separate information from dimensionality:** 256 features over ~144 training
  molecules can overfit, so a 20-dimensional embedding matches D exactly on width.

## Checks, before anything is read

1. **C1, floor reproduction.** R0's per-fold AUCs must be reported next to sw-enose's own
   figure (per-fold mean 0.791 on its random-molecule split, recomputed in the audit). Rule-3
   folds will differ; a floor below 0.70 or above 0.88 means something is wrong with the port
   of the receptor term, and the run stops.
2. **C2, permuted labels.** The full pipeline with M2OR responses permuted across pairs
   (seed 0) must give per-fold AUC in 0.45–0.55 for **D** and **E-held**.
3. **C3, embedding sanity.** E-held embeddings must differ between every pair of the 180
   molecules (none is bondless, so none should collapse), and the 5 fold models must each load
   and embed all 180.

## The bar

**Primary.** Paired margin per fold of **E-held** over **D**, both on the same folds.

- **Success:** mean paired margin ≥ **0.03** AUC, positive in **all 5** folds, **and** E-held
  beats R0 by ≥ 0.05 on average. The last clause matters: a representation that beats
  descriptors while neither beats the floor has shown nothing about molecules.
- **Failure:** mean paired margin < **0.01**, or negative in **2 or more** folds.
- **Inconclusive:** anything else.

**Secondary, reported, deciding nothing:** D, E-all, E-20 and the agonist-profile variants
against R0; E-all against E-held (how much the in-sample embedding flatters itself); and the
margin restricted to the 14 receptors with ≥ 10 positives.

Why 0.03: sw-enose's own receptor bar was +0.05 over its floor, set for a model against no
model. This compares two representations, where the shared receptor term dominates both, so a
smaller margin is still meaningful. It is fixed here and not negotiable afterwards.

## Expectation, stated before the run

**Failure is the more likely outcome, and the test is still worth running.** With a median of 7
positives per receptor, nothing the features do can overcome the label constraint, and five
routes to receptor prediction have already failed on this data. The reason to run it anyway is
that all five used representations that milestone 4 showed to be weak far from training, and
this is the one that was not.

If it fails, the finding is sharper than another null: *even a representation that demonstrably
carries transferable structure–percept information does not predict receptor responses here*,
which closes the feature side of the question and leaves only the label side.

## Division of labour, and what sw-enose receives

Dependencies point from new to old: **sw-enose does not import sw-qsor.** So sw-qsor runs this
and hands over artefacts:

1. `reports/07_pom_embedding.csv.gz` — the 256-d E-all embedding for the 180 M2OR molecules,
   keyed by InChIKey, with the POM commit, settings and date in a header comment. sw-enose can
   use it without running PyTorch.
2. A results note for sw-enose stating the verdict, the floor under rule-3 folds, and the
   caveats below.
3. `sw_qsor/pom.py` and the rule-3 grouping, already there to copy.

M2OR data is **read** from a sw-enose checkout given as `--sw-enose-dir` and never vendored or
copied into sw-qsor, as milestone 4's D1 did. Its licence is sw-enose's to state.

## Caveats to carry into the results, whatever they are

- **One dataset, one learner, one seed per variant.** A null result is about this setting.
- **The embedding is trained on percepts, and percepts are not receptor responses.** If the
  biological path from receptor activation to percept is many-to-one, a percept-optimal
  representation may discard exactly the receptor-level detail needed here. That is a reason a
  null result would not be surprising, and is not a defect of the test.
- **E-held removes percept-label leakage for the test molecules, not the fact that GS+LF and
  M2OR overlap.** 163 of 180 molecules are in GS+LF; E-held only ensures no model saw the ones
  it is scored on.
- **The 59 receptors are not representative.** They are the best-measured 6%, so a positive
  result would not extend to the 719 with no agonist.

## Not in milestone 5

- The other 961 receptors, EC50 regression, QM/MM, or anything sw-enose has already closed.
- Changes to POM's settings, other architectures, or fine-tuning POM on receptor data.
- The compilation check from `note-2-from-sw-enose.md` §2, still open and unscheduled
  (`next-session.md`); milestone 5 uses no Pyrfume numeric archive.
- Anything generative.

## Deliverables

- `sw_qsor/receptors.py`: M2OR loading by path, the receptor-rate term, the descriptor set
  (copied from sw-enose with its origin noted), and the agonist-profile features — with tests.
- `demo_milestone5.py`: checks, then the comparison, then the verdict. POM models cached per
  fold so a crash resumes.
- `reports/07_m5_per_fold.csv`, `reports/07_pom_embedding.csv.gz`, and a results section
  appended here whatever the outcome.

## Amendment, 18 Nov 2026, before the run (no comparison result read)

A smoke run (1-epoch models, separate cache, output outside `reports/`) stopped at C1 and
then failed C3. Both were faults in the checks as specified, not in the code, and the
diagnosis of each needed no comparison result.

### C1 was anchored to a number that cannot apply here

C1 required the chemistry-free floor on the 59 receptors to fall in 0.70–0.88, anchored to
sw-enose's 0.791. **Measured: the floor on the 59 is 0.622 on sw-enose's own split and 0.633
on rule-3 folds.** The port is not at fault: run under sw-enose's own conditions (all 1,020
receptors, its random molecule split) the ported receptor term gives **0.7905** against the
audited **0.791**.

The cause is the receptor subset. **719 of 1,020 receptors have no agonist at all**, so every
one of their pairs is negative and the receptor-rate term separates them for free. Most of
sw-enose's headline floor is those 719. Restricted to receptors that have something to learn,
the floor is much lower, and the response-rate spread falls accordingly (sd 0.071 over all
receptors against 0.121 within the 59, but with no zero-rate receptors to anchor it).

**C1 is replaced by a test of the port rather than a guess at a number:** the ported receptor
term must reproduce sw-enose's floor under sw-enose's own conditions to within 0.01. The floor
on the 59 under rule-3 folds is then *reported*, and gates nothing.

**This is a finding for sw-enose in its own right.** Its receptor bar was set against a floor
of 0.712/0.791 computed over all receptors. On the subset where any model could learn, the
floor is about 0.62, so there was more room for chemistry than the headline suggested. Its
models still failed on their own terms; the reframing does not change that.

### C3 was unsatisfiable, for a substantive reason

C3 required all 180 embeddings to be distinct. **Measured: 176 are.** Four pairs collapse,
and they are exactly the stereoisomer pairs in the set:

| Collapsed pair | |
|---|---|
| geraniol / nerol | E/Z |
| (+)-menthol / (−)-menthol | enantiomers |
| **(R)-carvone / (+)-carvone** | **enantiomers** |
| (8E)- / (8Z)-cyclohexadec-8-en-1-one | E/Z |

Their featurised graphs are byte-identical in both atom and bond features, because OpenPOM's
featuriser encodes neither chirality nor double-bond geometry. **The published representation
cannot distinguish stereoisomers.** The carvones are the textbook case of stereoisomers that
smell different. This is consistent with GS+LF being distributed as non-stereo SMILES: there
was no stereochemistry in the training labels to learn from.

**C3 becomes:** embeddings must be distinct except where the featurised graphs are identical,
and the collapsed groups are reported.

### Disclosed, and deliberately not changed

The bar's clause "E-held beats R0 by at least 0.05" was written with a floor of about 0.79 in
mind. Against a floor of about 0.63 it is **easier to satisfy than intended**. Raising it now
would be moving a bar after seeing data, which is worse than leaving it mis-set, so it stands
exactly as committed and this note records the weakness.

### Correction to a stated number

The plan says the 180 molecules fall in 115 rule-3 groups. That was measured by grouping the
180 alone. Grouping over the **union** with GS+LF, which is what the plan requires and what
the run does, single linkage chains some of them together through GS+LF molecules, giving
**107 groups**. Fold sizes are unchanged at 36 molecules each.

## Decided at review (18 Nov 2026): all five as recommended

1. **The bar stays 0.03, with the "also beat the floor by 0.05" clause.** sw-enose's own 0.05
   was a model against no model; this compares two representations sharing a receptor term
   that dominates both. The second clause stops a representation "winning" while neither it
   nor descriptors beat the chemistry-free floor.
2. **E-held is primary.** The 5 extra trainings (about 45 minutes) buy the only comparison
   that is fair to descriptors, which involve no fitting at all. E-all is reported alongside.
3. **E-20 is kept**, with PCA fitted on training molecules only, so no test fold leaks into
   the projection.
4. **The agonist-profile variants are included**, reported separately and not deciding the
   verdict, so the comparison is against sw-enose's best model rather than a weaker form of
   its hypothesis.
5. **Scoring is pooled over the 59 receptors' pairs within each fold.** A median of 7
   positives per receptor gives about 1.4 per fold, so per-receptor AUC is not measurable.
   **Stated limitation:** a pooled score weights heavily screened receptors more, so the
   result is dominated by the best-measured receptors among an already best-measured 6%.

## Results (18 Nov 2026)

Run once with `python demo_milestone5.py --sw-enose-dir ../sw-enose`, from `3c80750`, plan and
amendment unmodified: 07:45 to 08:50, six POM trainings at about 10 minutes each. Log in
`data/m5_run.log` (gitignored); per-fold table in `reports/07_m5_per_fold.csv`.

### Checks: all passed

- **C1:** the ported receptor term gives **0.7905** under sw-enose's own conditions against its
  audited **0.791**. Reported, gating nothing: the floor on the 59 receptors under rule-3 folds
  is **0.6332**.
- **C2:** permuted labels give 0.4934 (D) and 0.4858 (E-held).
- **C3:** 180 molecules give 176 distinct featurised graphs, and every fold model gives exactly
  176 distinct embeddings. The four collapses are the stereoisomer pairs.

### Verdict: **FAILURE**

| Condition | Required | Observed | Met |
|---|---|---|---|
| Mean paired margin, E-held over D | ≥ 0.03 | **−0.0278** | no |
| Folds with margin > 0 | 5/5 | **1/5** | no |
| E-held over R0 | ≥ 0.05 | **−0.0153** | no |

Pooled AUC over the 59 receptors' pairs, per fold:

| | fold0 | fold1 | fold2 | fold3 | fold4 | mean | over R0 |
|---|---|---|---|---|---|---|---|
| R0 (receptor rate alone) | 0.677 | 0.695 | 0.587 | 0.587 | 0.619 | **0.6332** | — |
| D (20 descriptors) | 0.641 | 0.642 | 0.689 | 0.587 | 0.670 | 0.6457 | +0.0125 |
| **E-held (primary)** | 0.614 | 0.646 | 0.663 | 0.585 | 0.580 | **0.6179** | **−0.0153** |
| E-all (in-sample) | 0.627 | 0.680 | 0.718 | 0.724 | 0.655 | 0.6809 | +0.0477 |
| E-20 | 0.601 | 0.725 | 0.716 | 0.713 | 0.630 | 0.6770 | +0.0438 |
| D + agonist profile | 0.650 | 0.695 | 0.683 | 0.676 | 0.637 | 0.6681 | +0.0349 |
| E-held + agonist profile | 0.647 | 0.715 | 0.695 | 0.661 | 0.646 | 0.6729 | +0.0397 |

### What it means

1. **Nothing here predicts receptor responses well.** Every representation lands between 0.618
   and 0.681 against a floor of 0.633. sw-enose's own descriptors beat the floor by **+0.0125**
   in 2 of 5 folds, which is consistent with its own conclusion that the route is closed.
2. **The clean embedding is worse than descriptors and worse than the floor.** A representation
   that demonstrably generalises beyond similarity on percepts (milestone 4) contributes
   nothing here. The plan's stated expectation was failure, and the reason given there stands:
   the constraint is labels, not features.
3. **Where there is most to learn, nothing learns.** On the 14 receptors with ≥ 10 positives,
   D scores **0.5578** and E-held **0.4939** — at or below chance. Those receptors are where
   the receptor-rate term has least to contribute, so what remains is chemistry alone, and
   chemistry alone predicts nothing.
4. **The honest-embedding decision changed the answer.** E-all, the embedding from a model
   trained on all of GS+LF, beats E-held by **+0.0631**. Had the plan used the downloadable
   model, as a practitioner would, it would have reported +0.0477 over the floor and +0.035
   over descriptors — a far more flattering picture, from an embedding that had seen 163 of the
   180 molecules' percept labels. It still would not have passed, at 3 of 5 folds.
5. **Width, not leakage, explains most of E-held's poor showing.** E-20, the same embedding cut
   to 20 principal components, beats E-held by **+0.0591** and nearly matches E-all. With about
   144 training molecules, 256 features overfit. The E-20 control earned its place.

### Not pre-specified, and therefore deciding nothing

The margins of E-20 and E-all over D were not in the plan's secondary list; they are arithmetic
on reported numbers and are labelled as after-the-fact. **E-20 − D = +0.0313 (3/5 folds)** and
**E-all − D = +0.0352 (3/5 folds)**. Both clear the 0.03 mean but neither is positive in all 5
folds, so **no variant passes the bar**, and the fold-to-fold variation (−0.04 to +0.13) is
larger than the mean. A compressed embedding is a hypothesis worth a pre-registered test, not
a result.

### Findings for sw-enose beyond the verdict

- **Its chemistry-free floor is mostly empty receptors.** 0.791 over all 1,020 receptors
  becomes **0.633** on the 59 that have ≥ 5 positives, because 719 receptors have no agonist
  and their all-negative pairs are separated for free. Its models were measured against a bar
  that was high for the wrong reason, though they failed on their own terms regardless.
- **The published representation cannot distinguish stereoisomers.** Geraniol/nerol, the two
  menthols, **the two carvones** and an E/Z macrocycle have byte-identical featurised graphs,
  because OpenPOM's featuriser encodes neither chirality nor double-bond geometry.
- **The embedding is delivered anyway**: `reports/07_pom_embedding.csv.gz`, 256 dimensions for
  all 180 M2OR odorants, from one model trained on all of GS+LF. On this evidence it should
  not be expected to help, and a compressed form would be the thing to try.

### The standing conclusion

Six routes to receptor prediction have now failed on this data: measured-EC50 extrapolation,
QM/MM, descriptor models, fingerprint neighbour lookup, and now a learned representation that
works on percepts, in two forms. **The feature side of the question is closed.** What remains
is the label side: 719 receptors with no agonist, and a median of 7 among those that have any.
That is a measurement problem, not a modelling one.
