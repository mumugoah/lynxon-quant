"""src/research/timeseries 的测试。"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from data import load_universe
from metrics import log_returns
from research.timeseries import (
    acf,
    confidence_band,
    diagnose_returns,
    is_random_walk_like,
    synthetic_random_walk,
    vol_clustering,
)

TOL = 1e-9
MAX_LAG = 10
SEED = 42


def test_acf_known_ar1() -> None:
    # 手工 AR(1)-ish：用已知短序列核对有偏 ACF 公式
    x = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    n = len(x)
    mu = x.mean()
    d = x - mu
    c0 = float(np.dot(d, d) / n)
    c1 = float(np.dot(d[1:], d[:-1]) / n)
    expected_rho1 = c1 / c0
    got = acf(x, max_lag=2)
    assert math.isclose(got[0], expected_rho1, rel_tol=0, abs_tol=TOL)
    assert got.shape == (2,)
    assert np.all(np.abs(got) <= 1.0 + 1e-12)


def test_acf_white_noise_small() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    rho = acf(x, max_lag=5)
    # 白噪声下各阶应接近 0（宽松）
    assert float(np.max(np.abs(rho))) < 0.15


def test_confidence_band_default_alpha() -> None:
    n = 100
    band = confidence_band(n, alpha=0.05)
    expected = float(stats.norm.ppf(0.975)) / math.sqrt(n)
    assert math.isclose(band, expected, rel_tol=0, abs_tol=TOL)
    assert math.isclose(band, 1.96 / math.sqrt(n), rel_tol=0, abs_tol=1e-3)


def test_synthetic_random_walk_reproducible() -> None:
    a = synthetic_random_walk(50, sigma=0.02, seed=SEED)
    b = synthetic_random_walk(50, sigma=0.02, seed=SEED)
    c = synthetic_random_walk(50, sigma=0.02, seed=SEED + 1)
    assert a.shape == (50,)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    # 价格 = p0 + 累积冲击
    assert math.isclose(float(a[0]), 100.0, abs_tol=TOL)


def test_synthetic_rw_is_random_walk_like() -> None:
    # 验收：合成随机游走的收益无显著自相关
    prices = synthetic_random_walk(n=2000, sigma=0.01, seed=SEED)
    rets = np.diff(prices)
    assert is_random_walk_like(rets, max_lag=MAX_LAG) is True


def test_synthetic_rw_vol_clustering_near_zero() -> None:
    # 验收：合成 RW 的 |r| ACF 均值接近 0
    prices = synthetic_random_walk(n=2000, sigma=0.01, seed=SEED)
    rets = np.diff(prices)
    vc = vol_clustering(rets, max_lag=MAX_LAG)
    assert abs(float(np.mean(vc))) < 0.05


def test_real_sample_vol_clustering_exceeds_synthetic() -> None:
    # 验收：正式冻结宇宙整体的波动聚集显著强于合成 RW。
    universe = load_universe()
    prices = synthetic_random_walk(
        n=max(len(series.ohlcv) for series in universe.series), sigma=0.02, seed=SEED
    )
    synth_mean = float(np.mean(vol_clustering(np.diff(prices), max_lag=MAX_LAG)))

    real_means: list[float] = []
    for series in universe.series:
        r = log_returns(series.closes)
        real_means.append(float(np.mean(vol_clustering(r, max_lag=MAX_LAG))))

    # 个别低波动股票可能不显著，但绝大多数和整体均应明显高于白噪声。
    assert sum(m > synth_mean + 0.05 for m in real_means) >= len(real_means) - 2
    assert float(np.mean(real_means)) > synth_mean + 0.05


def test_diagnose_returns_fields() -> None:
    prices = synthetic_random_walk(500, sigma=0.02, seed=1)
    d = diagnose_returns(np.diff(prices), name="synth", max_lag=5)
    assert d.name == "synth"
    assert d.n == 499
    assert d.return_acf.shape == (5,)
    assert d.vol_cluster_acf.shape == (5,)
    assert d.random_walk_like is True
