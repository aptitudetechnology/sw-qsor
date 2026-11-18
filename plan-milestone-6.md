# Plan: milestone 6, the ceiling — how well can these labels be predicted at all?

**DRAFT, 18 Nov 2026. Not fixed until committed. No model has been run for this milestone.**
The dataset statistics below were measured in this session and are model-free, the same
category as milestone 1's counting.

## Why this comes now

Rule 2 made the project measure the **floor** before every result, and that discipline has
worked. Nothing in five milestones measures the **ceiling**. Milestone 4 scored 0.881 macro
AUC and we cannot say whether that is near-perfect or mediocre, because we have never
established how much of GS+LF's labelling is determined by structure at all.

Three measurements say the ceiling is the binding question:

1. **Two-thirds of the positive labels come from one source only.** On the **2,325 molecules
   described by both** GoodScents and Leffingwell, the union holds 15,509 positive
   (molecule, label) cells, and **only 5,149 of them (33.2%) are asserted by both sources**.
2. **One source recovers about half the other's positives.** Over the 98 shared labels with
   ≥ 20 Leffingwell positives among those molecules, GoodScents' label predicts Leffingwell's
   with median balanced accuracy **0.749**: median sensitivity **0.527**, median specificity
   0.985. Negatives are easy because labels are sparse; positives are not.
3. **The merged file is the union.** Measured: GS+LF contains 15,478 of the 15,509 union cells
   and nothing outside it. So the target every model in this project has been scored against
   is a union of two sources that agree on a third of what they assert.

A model trained and scored on that union may be learning two annotation conventions as much as
odour. Nobody, here or in the published work, has measured how much.

## A second thing the measurements exposed

**Molecules described by both sources carry about twice as many labels**: 6.67 on average in
the merged file, against 3.14 for GoodScents-only and 3.56 for Leffingwell-only molecules.
Source membership is an annotation fact, not a chemical one. If it is predictable from
structure — because the two databases emphasise different chemistry — then part of every
per-label AUC in this project, and in the published work, is a model learning *which database
would list this molecule*. That has to be measured before it can be dismissed.

## Questions

- **Q1 (primary), the cross-source ceiling.** Train on one source's labels; score the same
  held-out molecules against (a) that source's labels and (b) the other source's. How much
  of the apparent accuracy survives an independent annotation of the same molecule?
- **Q2 (primary), the membership artefact.** Is "described by both sources" predictable from
  structure, and does per-label AUC differ between both-source and single-source molecules?
- **Q3 (secondary), where the ceiling bites.** Is the gap in Q1 uniform across labels, or
  concentrated in the ones milestone 3 called quality words?
- **Q4 (primary), is the ceiling subjectivity or incompleteness?** When the two sources
  disagree, is it because they perceive differently, or because one simply did not mention a
  descriptor the other did? These have opposite consequences and the data can separate them.

## Data

OpenPOM's per-source files at the pinned commit `5434c4b`, already fetched
(`sw_qsor.datasets.load_openpom_source`). Measured here, by connectivity key:

| | Molecules |
|---|---|
| GoodScents | 3,918 |
| Leffingwell | 3,388 |
| **Both** | **2,325** |
| GoodScents only | 1,593 |
| Leffingwell only | 1,063 |
| Merged GS+LF | 4,981 |

Labels: the **137** shared by both vocabularies (Leffingwell lacks `cortex`).

## Q1: the cross-source ceiling

**Design.** Rule-3 groups and 5 folds over all 4,981 molecules, as milestones 3–5 use.

For each source A in {GoodScents, Leffingwell} and each fold:
- Train POM (milestone 4 settings, `sw_qsor.pom`, seed 0) on **A's labels** for A's molecules
  that are **not in the test fold and share no rule-3 group with it**.
- Score the test-fold molecules **that are in both sources** twice: against A's labels
  (`same-source`) and against the other source's labels (`cross-source`).

Both scorings use the identical model, identical molecules and identical folds. Only the
answer key changes, so the gap isolates annotation source from everything else.

**Reported:** macro AUC over labels with ≥ 10 positives in the scored set, per fold and
pooled, for same-source and cross-source, in both directions, with 2,000 joint group
bootstraps (seed 0) on the paired difference. Also the chemistry-free floor (`F-MW`) under
each answer key, because a lower cross-source AUC means little if the floor drops equally.

**The headline number this produces:** the cross-source macro AUC is an empirical ceiling for
"predicting an independent expert's odour labels from structure". Milestone 4's 0.881, which
was scored against the union of the same two sources, is then interpretable for the first
time.

## Q2: the membership artefact

Two measurements, both cheap and both model-free in their target:

1. **Is membership learnable?** Predict "in both sources" (2,325 of 4,981) from structure with
   RF-Morgan under the same rule-3 folds, against the F-MW floor. Report AUC. If it is near
   chance the artefact cannot be exploited; if it is high, it can.
2. **Does it inflate per-label AUC?** Take milestone 4's committed POM out-of-fold scores
   (`data/m4_scores/`, already computed, nothing retrained) and recompute macro AUC separately
   over both-source and single-source test molecules. A large gap means part of milestone 4's
   headline reflects annotation density rather than chemistry.

**Stated now:** Q2 can only qualify milestone 4's number, never retract it. Milestone 4's
verdict was a *margin over lookup and over a floor*, and all of those were measured on the
same molecules, so an artefact that lifts every model equally does not create a margin.

## Q3: where the ceiling bites

The Q1 same-minus-cross gap per label, against the label's total positives and against
milestone 4's label categories (chemical / quality / source, fixed in `plan-milestone-4.md`).
Reported with the same joint bootstrap. No threshold; this is descriptive.

## Q4: subjectivity or incompleteness?

**Why this is the most consequential question in the milestone.** A low ceiling means one of
two very different things:

- **Subjectivity.** Two experts smell the same molecule and describe it differently, partly
  because receptor polymorphisms make people perceive differently. Irreducible. If this
  dominates, the field is near its limit and better models are pointless.
- **Incompleteness.** Neither database tries to list every applicable descriptor; each records
  a few salient ones. Then a zero means *"not mentioned"*, not *"tested and absent"*, and
  every model in this project and in the published work has been trained with unmentioned
  labels as hard negatives. If this dominates, the ceiling is an artefact of how the target
  was built, and a different training objective could move it.

**The shape of the data already favours incompleteness**, which is why the test is worth
pre-registering rather than assuming the answer. Measured here, on the 2,325 molecules both
sources describe: GoodScents asserts 11,373 positive cells and Leffingwell 9,285, sharing only
5,149. The failure is overwhelmingly one source asserting what the other omits, not the two
contradicting each other. And the union roughly doubles the label count (6.67 against about
3.3 for single-source molecules) rather than confirming it.

**The test.** It needs no extra training: it reuses Q1's models.

Define, for each label, the **extra positives**: cells where source B says 1 and source A says
0, on molecules in both sources. Take the model trained on **A's labels** (Q1), and on
held-out molecules compare how it scores:

| Group | What a GoodScents-trained model should do |
|---|---|
| **A-positives** (A says 1) | score high — it was trained on these |
| **extra positives** (B says 1, A says 0) | **the question** |
| **shared negatives** (both say 0) | score low |

Statistic: the AUC separating **extra positives from shared negatives**, pooled over labels
with at least 10 extra positives, with 2,000 joint group bootstraps (seed 0). Run in both
directions. The chemistry-free floor (`F-MW`) is computed for the same contrast, because
extra positives might differ from shared negatives in molecular weight alone.

**Reading, fixed in advance:**

- **Incompleteness dominates:** the extra-positive AUC is **≥ 0.65** and its interval lies
  above the floor's. The model ranks the other source's extra positives well above negatives
  it was trained to call negative, which means it had already learned those molecules carry
  that quality and source A simply did not record it.
- **Subjectivity dominates:** the extra-positive AUC is **≤ 0.55**, or its interval includes
  the floor's. Source A's silence is informative, so the two sources genuinely differ.
- **Between:** reported as a mixture, with the number.

**Caveat, stated now.** A high extra-positive AUC is also consistent with the two sources
sharing a convention that a model can learn, rather than with either being right about the
molecule. The test distinguishes *predictable omission* from *genuine disagreement*; it cannot
confirm that the omitted label is perceptually correct. Nothing short of new panel data could.

**What follows if incompleteness dominates:** the recommended next step becomes a training
objective that treats unmentioned labels as unknown rather than negative, which is
positive-unlabelled learning. That would be its own pre-registered milestone, not an
extension of this one.

## Checks, before anything is read

1. **C1, reproduction.** Trained on the merged labels instead, the same code must reproduce
   milestone 4's rule-3 macro AUC of 0.8810 to within 0.01. This confirms the altered
   training set is the only thing that changed.
2. **C2, permuted labels.** One fold with the training labels permuted must give macro AUC in
   0.45–0.55.
3. **C3, answer-key independence.** The same-source and cross-source scorings must use
   identical model outputs: assert that the score matrices are the same object before the two
   AUC computations, so the gap cannot come from a code path.

## The bar

Q1 and Q4 are descriptive and have no pass/fail: they produce numbers the project does not
have. What **is** fixed in advance is how they will be read. Q4's two thresholds are in its
own section above; Q1's are here:

- **A ceiling well below current scores:** cross-source macro AUC more than **0.05** below
  same-source, with the bootstrap interval on the paired gap excluding 0. Then milestone 4's
  0.881 substantially reflects source-specific convention, and every accuracy figure in this
  project, including the published 0.8872, should be quoted against this ceiling.
- **A ceiling close to current scores:** gap below 0.02, or an interval including 0. Then the
  labels are largely source-independent and the accuracies mean what they appear to mean.
- **Between:** reported as such, with the number.

For Q2, "learnable membership" means RF-Morgan scores ≥ 0.70 against the F-MW floor; "inflates"
means a both-source minus single-source macro AUC gap above 0.03.

## Expectation, stated before the run

For **Q4: incompleteness dominates**, with an extra-positive AUC around 0.70. The asymmetry
in the counts points that way, and if it is right then the ceiling Q1 measures is softer than
it looks. I record it as an expectation precisely because the measurement could embarrass it.

For **Q1: a substantial gap, 0.05 or more.** Phase A measured only κ 0.42–0.56 between sources, and
the measurements above show one source recovering about half the other's positives. I expect
membership to be learnable (databases differ in coverage by chemical class) and the
both-source molecules to score higher. If instead the gap is small, that would be strong
evidence the labels capture something real and shared, and would raise my confidence in every
earlier result.

## What it changes either way

This milestone does not produce a better model. It tells us whether to keep building models
against these labels at all, and it gives every past and future number a scale. If the
ceiling is low, the useful next step is better labels, not better architectures — and that
conclusion would apply to the published work as much as to this project.

## Not in milestone 6

- New architectures, tuning, or changes to POM's settings.
- Arctander (its vocabulary mapping covers 63 labels, and its provenance caveat from Phase A
  would confound a ceiling estimate).
- Any attempt to **correct** the labels. Measuring the ceiling is this milestone; acting on it
  is a new question.

## Deliverables

- `demo_milestone6.py`, POM models cached per source and fold (10 trainings, about 90 minutes
  at milestone 4's measured rate).
- `reports/08_m6_ceiling.csv` (per label: same-source, cross-source, gap, extra positives,
  extra-positive AUC, category) and a results section appended here whatever the outcome.

## Open for review before this is committed

1. **The 0.05 "ceiling well below" threshold** and the 0.02 lower one.
2. **Scoring only the 2,325 both-source molecules.** They are the only ones with two
   annotations, but they are also the better-described half of the dataset, so the ceiling is
   estimated on the most favourable molecules.
3. **Both directions** (train GS score LF, and train LF score GS) rather than one, which
   doubles the training cost to about 90 minutes.
4. **Using milestone 4's cached scores for Q2** rather than retraining, which is free and
   exact but ties Q2 to that run's seeds.
5. **Q4's thresholds** (0.65 for incompleteness, 0.55 for subjectivity) and its contrast,
   extra positives against shared negatives rather than against all of source A's negatives.
