"""Metric definitions used in every results.csv.

    python -m pytest tests -q
"""
import numpy as np
import pytest

from src.engine.metrics import mase, persistence_forecast, r2, r2_market


def test_persistence_forecast_shifts_by_horizon():
    y = np.arange(10.0)
    naive = persistence_forecast(y, 3)
    assert np.isnan(naive[:3]).all()
    assert np.array_equal(naive[3:], y[:-3])


def test_mase_of_persistence_is_one():
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.normal(size=200)) + 100
    naive = persistence_forecast(y, 7)
    assert mase(naive, y, naive=naive) == pytest.approx(1.0)


def test_mase_below_one_for_better_forecast():
    rng = np.random.default_rng(1)
    y = np.cumsum(rng.normal(size=300)) + 100
    naive = persistence_forecast(y, 7)
    better = y + rng.normal(scale=0.1, size=y.size)
    assert mase(better, y, naive=naive) < 1.0


def test_mase_without_baseline_is_nan():
    assert np.isnan(mase(np.ones(5), np.ones(5)))


def test_r2_market_ignores_price_level_differences():
    rng = np.random.default_rng(2)
    t = np.stack([rng.normal(size=100) + 10, rng.normal(size=100) + 5000], axis=1)
    p = t + rng.normal(scale=1.0, size=t.shape)
    pooled, per_market = r2(p, t), r2_market(p, t)
    assert pooled > 0.99
    assert per_market < 0.6


def test_r2_market_skips_constant_markets():
    t = np.stack([np.arange(10.0), np.full(10, 3.0)], axis=1)
    assert r2_market(t, t) == pytest.approx(1.0)
