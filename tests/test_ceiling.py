"""Unit tests for Milestone 6 ceiling, membership inflation, and Q4 helpers."""

import numpy as np

from sw_qsor.ceiling import (
    membership_floor_auc,
    q1_ceiling_stats,
    q2_membership_inflation,
    q4_extra_positive_stats,
)


def test_q1_zero_gap_when_answer_keys_identical():
    rng = np.random.default_rng(0)
    n, m = 200, 5
    folds = np.arange(n) % 5
    groups = np.arange(n) // 2
    Y = (rng.random((n, m)) < 0.2).astype(np.int8)
    scores = Y + rng.normal(0, 0.5, size=(n, m))
    res = q1_ceiling_stats(scores, Y, Y, folds, groups, np.arange(m), n_boot=50, seed=0)
    assert np.isclose(res["pooled_same"], res["pooled_cross"])
    assert np.isclose(res["gap"]["estimate"], 0.0)
    assert np.isclose(res["gap"]["lo"], 0.0)
    assert np.isclose(res["gap"]["hi"], 0.0)


def test_q1_positive_gap_when_cross_key_is_noise():
    rng = np.random.default_rng(1)
    n, m = 250, 4
    folds = np.arange(n) % 5
    groups = np.arange(n)
    Y_same = (rng.random((n, m)) < 0.25).astype(np.int8)
    Y_cross = (rng.random((n, m)) < 0.25).astype(np.int8)
    scores = Y_same + rng.normal(0, 0.3, size=(n, m))
    res = q1_ceiling_stats(scores, Y_same, Y_cross, folds, groups, np.arange(m), n_boot=100, seed=0)
    assert res["pooled_same"] > 0.9
    assert 0.4 < res["pooled_cross"] < 0.6
    assert res["gap"]["lo"] > 0.25


def test_q4_separates_incompleteness_from_random_disagreement():
    rng = np.random.default_rng(2)
    n, m = 400, 3
    folds = np.arange(n) % 5
    groups = np.arange(n)
    latent = rng.normal(size=(n, m))
    true_pos = latent > 0.5
    # Source A observes 50% of true positives; Source B observes 50% independently (incompleteness)
    Ya = true_pos & (rng.random((n, m)) < 0.5)
    Yb_incomp = true_pos & (rng.random((n, m)) < 0.5)
    # Source B independent of latent (pure disagreement/noise)
    Yb_noise = rng.random((n, m)) < 0.15

    res_incomp = q4_extra_positive_stats(latent, Ya, Yb_incomp, folds, groups, min_extra=5, n_boot=50)
    res_noise = q4_extra_positive_stats(latent, Ya, Yb_noise, folds, groups, min_extra=5, n_boot=50)
    assert res_incomp["macro_extra"] > 0.85
    assert res_incomp["macro_apos_ref"] > 0.85
    assert 0.40 < res_noise["macro_extra"] < 0.60


def test_q2_detects_pooled_membership_inflation():
    # Pure membership score: stratum A has 40% positives, stratum B has 5% positives;
    # within each stratum the score carries zero odour signal (AUC = 0.5),
    # while pooled AUC is inflated well above 0.5!
    rng = np.random.default_rng(3)
    n, m = 400, 4
    folds = np.arange(n) % 5
    in_a = np.arange(n) < 200
    in_b = ~in_a
    Y = np.zeros((n, m), dtype=np.int8)
    Y[in_a] = (rng.random((in_a.sum(), m)) < 0.40).astype(np.int8)
    Y[in_b] = (rng.random((in_b.sum(), m)) < 0.05).astype(np.int8)

    # Score depends ONLY on stratum membership + tiny random noise
    scores = in_a[:, None].astype(float) + rng.normal(0, 0.05, size=(n, m))
    res = q2_membership_inflation(Y, scores, folds, {"a": in_a, "b": in_b}, min_pos=5)
    assert abs(res["weighted_within_stratum_auc"] - 0.5) < 0.08
    assert res["pooled_macro_auc"] > 0.68
    assert res["inflation"] > 0.15

    # Membership floor should also exceed 0.68 using the 1-D score
    mf = membership_floor_auc(Y, scores[:, 0], folds, np.arange(m))
    assert mf["pooled_macro_auc"] > 0.68
