"""Unit tests for Milestone 7 PU-EM propensities, targets, BCE reduction (C1), and metrics."""

import numpy as np
import torch

from sw_qsor.pom import TrainConfig, featurize, predict
from sw_qsor.pu import (
    calibration_summary,
    capture_recapture_propensities,
    pr_auc_columns,
    pu_em_targets,
    train_pu,
    weighted_bce_loss,
)


def test_capture_recapture_shrinkage_and_floor():
    # Label 0: 100 shared of 200 GS, 200 LF -> c_gs ~ 0.5, c_lf ~ 0.5
    # Label 1: 0 shared of 20 GS, 20 LF -> shrunk toward pooled recall and floored >= 0.20
    # Label 2: 50 shared of 50 GS, 50 LF -> high recall near 1.0
    n = 400
    Yg = np.zeros((n, 3), dtype=np.int8)
    Yl = np.zeros((n, 3), dtype=np.int8)
    Yg[:200, 0] = 1
    Yl[100:300, 0] = 1  # 100 shared
    Yg[:20, 1] = 1
    Yl[20:40, 1] = 1  # 0 shared (disjoint)
    Yg[:50, 2] = 1
    Yl[:50, 2] = 1  # 50 shared

    c_gs, c_lf, c_u = capture_recapture_propensities(Yg, Yl, m0=10.0, c_min=0.20)
    assert 0.45 < c_gs[0] < 0.55
    assert c_gs[1] >= 0.20 and c_lf[1] >= 0.20
    assert c_gs[2] > 0.85 and c_lf[2] > 0.85
    assert np.all((c_u >= c_gs) & (c_u >= c_lf) & (c_u <= 1.0))


def test_pu_em_targets_exact_bce_reduction_and_extreme_logits():
    logits = torch.tensor([[-50.0, 0.0, 50.0], [10.0, -10.0, 2.0]])
    y_obs = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    c_one = torch.ones_like(y_obs)

    # Exact bit-for-bit reduction when c == 1
    t1 = pu_em_targets(logits, y_obs, c_one)
    assert torch.equal(t1, y_obs)

    # Extreme logits stay strictly finite and inside [0, 1] for c < 1
    c_half = torch.full_like(y_obs, 0.5)
    t_half = pu_em_targets(logits, y_obs, c_half)
    assert torch.isfinite(t_half).all()
    assert ((t_half >= 0.0) & (t_half <= 1.0)).all()
    assert t_half[0, 1] == 1.0 and t_half[1, 0] == 1.0
    assert abs(float(t_half[0, 2]) - 1.0) < 1e-5  # p ~ 1 -> posterior ~ 1
    assert float(t_half[0, 0]) < 1e-6  # p ~ 0 -> posterior ~ 0


def test_pu_em_fixed_point_recovers_true_probability():
    # For any true probability p* and propensity c, E[y_tilde | x] = p* exactly at p = p*
    for p_star in [0.05, 0.25, 0.60, 0.90]:
        for c in [0.25, 0.50, 0.80]:
            z = torch.tensor([[np.log(p_star / (1.0 - p_star))]], dtype=torch.float32)
            t_pos = float(pu_em_targets(z, torch.ones_like(z), torch.tensor([[c]])))
            t_neg = float(pu_em_targets(z, torch.zeros_like(z), torch.tensor([[c]])))
            expected = c * p_star * t_pos + (1.0 - c * p_star) * t_neg
            assert np.isclose(expected, p_star, atol=1e-6)


def test_train_pu_c1_bit_identical_to_bce_when_c_is_one():
    smiles = ["CCO", "CC(=O)O", "c1ccccc1", "CC(=O)OCC", "CCCCO", "CC(C)CCO", "c1ccc(O)cc1", "CCCC(=O)O"]
    graphs = [featurize(s) for s in smiles]
    rng = np.random.default_rng(0)
    Y = (rng.random((len(smiles), 3)) < 0.4).astype(np.int8)
    Y[0, :] = 1  # guarantee at least one positive per label
    cfg = TrainConfig(epochs=3, batch_size=4, threads=2)

    m_bce = train_pu(graphs, Y, seed=0, propensities=None, warmup_epochs=1, cfg=cfg)
    m_pu1 = train_pu(graphs, Y, seed=0, propensities=np.ones(3), warmup_epochs=1, cfg=cfg)
    p_bce, _ = predict(m_bce, graphs)
    p_pu1, _ = predict(m_pu1, graphs)
    assert np.max(np.abs(p_bce - p_pu1)) < 1e-6

    # With c < 1, PU-EM runs cleanly, stays finite, and shifts unlabelled soft targets > 0
    m_pu = train_pu(graphs, Y, seed=0, propensities=np.full(3, 0.5), warmup_epochs=1, cfg=cfg)
    assert not m_pu.pu_stats_["has_nonfinite"]
    assert 2 in m_pu.pu_stats_["zero_target_means"]
    assert 0.0 < m_pu.pu_stats_["zero_target_means"][2] < 1.0


def test_secondary_metrics():
    Y = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
    P = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
    ap = pr_auc_columns(Y, P)
    assert np.allclose(ap, [1.0, 1.0])
    cal = calibration_summary(Y, P, np.array([0, 1]))
    assert cal["mean_p_pos"] > 0.8
    assert cal["mean_p_neg"] < 0.2
    assert cal["brier"] < 0.05
