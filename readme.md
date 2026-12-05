# sw-qsor

**Quantitative structure–odour relationships: predicting what a molecule smells like, and
testing such predictions honestly.**

Milestones 1–7 are complete (see Status below). The rules in this file were written before any
code existed so they could not be adjusted to fit a result.

## The suite

`sw-qsor` is part of a four-project software-defined electronic nose suite testing four distinct
claims on published data:

| Project | Input → Output | Claim | Status |
|---|---|---|---|
| [sw-enose](https://github.com/aptitudetechnology/sw-enose) | air → mucus → receptor → neural stages; MOX arrays | Olfaction should be modelled mechanistically | Biomimetic stages tie generic controls; receptor prediction closed (6 routes failed) |
| [sw-ppb](https://github.com/aptitudetechnology/sw-enose/tree/main/sw-ppb) | MOX sensor arrays → gas concentration | Sensor arrays can resolve a 3× clinical breath ratio across drift | M1–M2 done: MIUN sulfur class closed (Rule 7); restoring 3× across 36m MOX drift takes `k=5` × 3 reps fresh recalibration (`21/25`) |
| **sw-qsor** | molecular structure → 138 population descriptors | Structure maps directly to percept | **M1–M7 done**: OpenPOM beats lookup (`+0.081` far out); incompleteness dominates (`0.823`); PU-EM ranking closed |
| [sw-odor-judge](https://github.com/aptitudetechnology/sw-odor-judge) | molecular structure → one person's response | The individual, not the average, is the predictable unit | **M1–M2 STOP**: both pleasantness (`+0.022` headroom) and detection (Rasch hits Bayes floor, 4b `0.012`) closed on Keller 2016 |

See the unified synthesis in [suite-technical-report.md](https://github.com/aptitudetechnology/sw-enose/blob/main/reports/suite-technical-report.md) and the 14-chapter narrated explainer in `sw-enose/video/index.html`.

## What it is

Given a molecule's structure, predict its perceptual properties: what it smells like, how
strongly, and at what concentration a person can detect it. Software only, built on published
data.

Two halves, and the second is the point:

1. **Models.** Structure in, percept out.
2. **Benchmarks.** Evaluation harnesses that make it hard to fool yourself. Accuracy figures in
   this area depend entirely on how the data was split, and the splits reported are often not
   the hard ones.

## Scope: prediction, not design

The project predicts the perceptual properties of molecules that already exist and have been
characterised. It does not generate novel molecules to meet a target odour profile.

That line is drawn deliberately rather than by accident of what has been built so far.
Predicting what a known compound smells like is a question about published measurements.
Generating new compounds with specified properties is molecular design, which carries
obligations this project is not set up to meet — and the two get conflated easily once a model
that scores structures exists, because running it backwards is a small technical step and a
large change in what the project is.

If generation ever becomes interesting here, it starts with a fresh decision and its own
document, not by extending a scoring model.

[sw-enose](https://github.com/aptitudetechnology/sw-enose) is a biomimetic nose: air to mucus by
Henry's law, mucus to receptor activation by measured EC50 values, then the fly's own processing
stages (convergence, divisive normalisation, sparse expansion). Testing whether those biological
stages earn their place is what that project exists to do.

sw-qsor skips all of it and maps structure directly to percept. That is a different claim about
how olfaction should be modelled, so it gets a different repository rather than quietly becoming
a second architecture inside the first.

It also starts from something sw-enose established the hard way. Three independent routes to
predicting *receptor* responses were tested there and all failed: fitting the measured EC50s of
related compounds, physics-based QM/MM binding energies, and statistical models over 24,735
published receptor–odorant pairs. Receptor-level prediction is closed on current public data.
Perceptual prediction is a different target with more data behind it, and appears tractable —
which is the bet this project makes.

## The rules, fixed now

These come from mistakes made in sw-enose, each of which produced a convincing wrong answer
before it was caught.

1. **Count distinct molecules, never rows.** A dataset of "24,735 pairs" turned out to rest on
   180 molecules in 37 scaffold groups. The molecule count is the sample size for anything
   structural; the row count is decoration.
2. **Establish the floor before building the model.** Measure what can be predicted *without*
   structure — from label frequency, from dataset quirks, from whatever is free. In sw-enose a
   chemistry-free baseline reached AUC 0.75, so a model scoring 0.80 would have looked like a
   success while having learned nothing about molecules. Every result is reported as the margin
   over its matched floor.
3. **Hold out groups of analogues, not just molecules.** A random split puts close analogues on
   both sides, and the model wins by recognising a neighbour. Fixed on 17 Nov 2026, before any
   result (`reports/02_grouping.md`):
   - A group is a connected component of the graph linking molecules whose Morgan fingerprints
     (radius 2, 2048 bits) have Tanimoto similarity ≥ 0.70, and records of the same molecule
     (InChIKey connectivity block) to each other. No train–test pair is that similar.
   - Whole groups go to 5 folds, largest first, each to the smallest fold so far
     (`sw_qsor.splits`).
   - Groups are computed over every molecule in the experiment together, deduplicated first,
     including across datasets.
   - Every result, the floor included, is also reported binned by each test molecule's
     similarity to its nearest training molecule: < 0.4, 0.4–0.5, 0.5–0.6, 0.6–0.7.
     The guarantee stops at 0.70, and in GS+LF most test molecules sit just below it.

   Murcko scaffolds were the original plan and were rejected: 45% of GS+LF is acyclic and
   collapses into a single empty scaffold.
4. **Fix the bar before the run,** in writing, including what counts as failure.
5. **Negative results are results.** They are recorded with the same care as positive ones, in
   the same files. Most of what sw-enose established is negative, and it is the more useful half.
6. **Provenance on every number.** Measured or synthetic, with a source. Refuse rather than
   guess; a model that invents a value is worse than one that declines.

## Status

Milestone 1 complete (`plan.md`). Milestone 2 (`plan-milestone-2.md`) ran once, on one label
(`floral`): a random forest on Morgan fingerprints beat the better of two molecular-weight
floors by 0.097 AUC, positive in every fold and on molecules far from training. On those far
molecules it did no better than averaging the labels of the ten most similar training
molecules. Milestone 3 (`plan-milestone-3.md`) repeated the protocol on all 112 well-populated
labels: 71 pass, and the margin transfers to Arctander. But on molecules unlike the training
set, neither dataset shows learning beyond similarity for that forest. Milestone 4
(`plan-milestone-4.md`) tested the published graph network (OpenPOM, reimplemented). Under rule 3
it keeps 0.881 of its published 0.887 macro AUC, and on unfamiliar molecules it beats
similarity lookup clearly (+0.08 AUC), so the earlier limit belongs to fingerprint forests.
Milestone 5 (`plan-milestone-5.md`) tested POM's embedding on sw-enose's 59 receptors with ≥ 5
positives and failed (−0.028 below 20 descriptors, 1/5 folds), closing the feature route on
receptors. Milestone 6 (`plan-milestone-6.md`) measured the cross-source ceiling and found
that low GoodScents–Leffingwell overlap (33% shared positives) is overwhelmingly incomplete
annotation rather than subjectivity (extra-positive AUCs 0.823 and 0.773 vs F-MW 0.631/0.593),
with negligible membership inflation (+0.0075 pooled vs within-stratum) and only 0.015–0.025
cross-source loss on a fixed answer key. Milestone 7 (`plan-milestone-7.md`) tested whether
propensity-aware PU-EM training improves cross-source ranking over standard BCE under 48–60%
single-source omission and stopped at the Phase 1 gate (`+0.0055` GS→LF, `+0.0027` LF→GS vs
`+0.010` bar; PR-AUC flat), closing the training-objective route on GS+LF ranking while
showing plain BCE cuts OpenPOM's `2l − 1` Brier calibration error by 27–40%.

```
python -m venv .venv && .venv/bin/pip install -e '.[test]'
.venv/bin/python scripts/fetch_gslf.py       # -> data/gslf/
.venv/bin/python scripts/fetch_pyrfume.py    # -> data/<archive>/
.venv/bin/pytest
```

Data is never vendored. Each fetched archive gets a `provenance.json` recording its pinned
commit, checksums, retrieval date and observed licence.

## Licence

MIT.
