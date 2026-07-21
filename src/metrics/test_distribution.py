"""src/metrics/distribution 的测试。

两部分：
1. 通用单测：直方图 / 偏度 / 超额峰度 / 尾部频率，期望值用 scipy 或独立公式交叉验证。
2. 正式冻结数据回归：通过 ``data.load_series`` 读取已复权 OHLCV，再计算日对数收益。
   逐只校验偏度、超额峰度、3σ 实测/理论比，钉到 ±0.01 容差；测试只读不联网。

肥尾验收：全部超额峰度 > 0；3σ 以外实测占比显著高于正态理论值（量级约数倍，课程 ~6x）。

接入复权后的正式数据后，除息日"假跳空"被抹平，峰度与 3σ 尾频不应高于旧未复权
快照（允许极小的数值舍入容差）。这属于朝真实肥尾的修正，不是退化。
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from data import load_series
from metrics import log_returns
from metrics.distribution import excess_kurtosis, histogram, skewness, tail_freq

TOL = 1e-9

# 正式冻结数据（OHLC 已按 Adj Close / Close 前复权）在 2021–2024 的快照。
BASELINE: dict[str, dict[str, float]] = {
    "NVDA": {"skew": 0.384655, "exkurt": 2.738250, "tail3_ratio": 4.058149},
    "AMD": {"skew": -0.074058, "exkurt": 1.552520, "tail3_ratio": 4.058149},
    "MSFT": {"skew": -0.112425, "exkurt": 1.940152, "tail3_ratio": 2.951381},
    "GOOGL": {"skew": -0.108698, "exkurt": 3.011629, "tail3_ratio": 4.795995},
    "PLTR": {"skew": 0.560888, "exkurt": 5.520757, "tail3_ratio": 5.164917},
}

# z02 的旧未复权收益快照。仅用于验证复权后的指标向“去掉假暴跌”方向移动。
LEGACY_UNADJUSTED: dict[str, dict[str, float]] = {
    "NVDA": {"exkurt": 2.738291, "tail3_ratio": 4.058149},
    "AMD": {"exkurt": 1.552520, "tail3_ratio": 4.058149},
    "MSFT": {"exkurt": 1.945477, "tail3_ratio": 3.320304},
    "GOOGL": {"exkurt": 3.010886, "tail3_ratio": 4.795995},
    "PLTR": {"exkurt": 5.520757, "tail3_ratio": 5.164917},
}
BASELINE_TOL = 0.01


# --------------------------------------------------------------------------- #
# 通用单测
# --------------------------------------------------------------------------- #
def test_histogram_known() -> None:
    r = [0.0, 1.0, 2.0, 3.0]
    h = histogram(r, bins=2)
    # 区间 [0,1.5) 与 [1.5,3]，各 2 个
    np.testing.assert_allclose(h["edges"], [0.0, 1.5, 3.0], atol=TOL)
    np.testing.assert_array_equal(h["counts"], [2, 2])
    assert len(h["edges"]) == len(h["counts"]) + 1
    assert int(h["counts"].sum()) == len(r)


def test_skewness_symmetric_is_zero() -> None:
    assert abs(skewness([-2.0, -1.0, 0.0, 1.0, 2.0])) < TOL


def test_skewness_matches_scipy() -> None:
    r = [0.01, -0.02, 0.03, -0.01, 0.02, 0.05, -0.04]
    assert math.isclose(skewness(r), float(stats.skew(r, bias=True)), rel_tol=0, abs_tol=TOL)


def test_excess_kurtosis_matches_scipy() -> None:
    r = [0.01, -0.02, 0.03, -0.01, 0.02, 0.05, -0.04]
    expected = float(stats.kurtosis(r, fisher=True, bias=True))
    assert math.isclose(excess_kurtosis(r), expected, rel_tol=0, abs_tol=TOL)


def test_excess_kurtosis_normal_near_zero() -> None:
    rng = np.random.default_rng(42)
    r = rng.standard_normal(200_000)
    assert abs(excess_kurtosis(r)) < 0.05


def test_tail_freq_theory_matches_normal_sf() -> None:
    tf = tail_freq(np.arange(100.0), 3.0)
    expected = 2.0 * float(stats.norm.sf(3.0))  # 用 scipy 的正态分布独立验证（不走 erfc）
    assert math.isclose(tf["theory"], expected, rel_tol=0, abs_tol=TOL)


def test_tail_freq_actual_independent() -> None:
    rng = np.random.default_rng(0)
    r = rng.standard_normal(10_000)
    tf = tail_freq(r, 2.0)
    mu, sigma = r.mean(), r.std(ddof=1)
    expected = float(np.mean(np.abs(r - mu) > 2.0 * sigma))
    assert math.isclose(tf["actual"], expected, rel_tol=0, abs_tol=TOL)


# --------------------------------------------------------------------------- #
# 冻结基线快照 + 肥尾验收
# --------------------------------------------------------------------------- #
def _returns(ticker: str) -> np.ndarray:
    return log_returns(load_series(ticker).closes)


def test_baseline_snapshot() -> None:
    for ticker, base in BASELINE.items():
        r = _returns(ticker)
        tf = tail_freq(r, 3.0)
        ratio = tf["actual"] / tf["theory"]
        assert math.isclose(skewness(r), base["skew"], rel_tol=0, abs_tol=BASELINE_TOL)
        assert math.isclose(excess_kurtosis(r), base["exkurt"], rel_tol=0, abs_tol=BASELINE_TOL)
        assert math.isclose(ratio, base["tail3_ratio"], rel_tol=0, abs_tol=BASELINE_TOL)


def test_adjustment_moves_tail_metrics_toward_real_values() -> None:
    """复权只会消除旧数据的除息假跳空，不应制造更肥的尾部。"""
    for ticker, legacy in LEGACY_UNADJUSTED.items():
        r = _returns(ticker)
        ratio = tail_freq(r, 3.0)["actual"] / tail_freq(r, 3.0)["theory"]
        assert excess_kurtosis(r) <= legacy["exkurt"] + BASELINE_TOL
        assert ratio <= legacy["tail3_ratio"] + BASELINE_TOL


def test_sample_is_fat_tailed() -> None:
    # 验收：样本超额峰度普遍 > 0（肥尾）
    for ticker in BASELINE:
        r = _returns(ticker)
        assert excess_kurtosis(r) > 0.0, f"{ticker} 超额峰度应 > 0"


def test_three_sigma_tail_excess() -> None:
    # 验收：3σ 以外实测仍显著高于正态理论值；MSFT 复权后为约 2.95x。
    for ticker in BASELINE:
        r = _returns(ticker)
        tf = tail_freq(r, 3.0)
        ratio = tf["actual"] / tf["theory"]
        assert ratio > 2.5, f"{ticker} 3σ 实测/理论比应显著 > 1，实际 {ratio:.2f}x"
