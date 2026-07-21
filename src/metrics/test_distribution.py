"""src/metrics/distribution 的测试。

两部分：
1. 通用单测：直方图 / 偏度 / 超额峰度 / 尾部频率，期望值用 scipy 或独立公式交叉验证。
2. 冻结基线快照：在 samples/ai_daily_returns.csv 上逐只校验偏度、超额峰度、3σ 实测/理论比，
   钉到 ±0.01 容差。该 CSV 由 scripts/fetch_sample.py 用 yfinance 一次性抓取并提交，
   测试只读不联网，保证可复现。

肥尾验收：全部超额峰度 > 0；3σ 以外实测占比显著高于正态理论值（量级约数倍，课程 ~6x）。

方向性预期（z05）：接入复权后的正式数据后，除息日"假跳空"被抹平，超额峰度预计"略降"
（朝真实肥尾的修正，非退化）。届时应更新本基线，并在 z05 的对接断言里说明该方向。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from metrics.distribution import excess_kurtosis, histogram, skewness, tail_freq

TOL = 1e-9
SAMPLE_CSV = Path(__file__).resolve().parents[2] / "samples" / "ai_daily_returns.csv"

# 冻结数值基线：未复权对数日收益（2021-2024），由 scripts/fetch_sample.py 生成。
# 字段含义：偏度、超额峰度、3σ 实测/理论比。
BASELINE: dict[str, dict[str, float]] = {
    "NVDA": {"skew": 0.384566, "exkurt": 2.738291, "tail3_ratio": 4.058149},
    "AMD": {"skew": -0.074058, "exkurt": 1.552520, "tail3_ratio": 4.058149},
    "MSFT": {"skew": -0.110772, "exkurt": 1.945477, "tail3_ratio": 3.320304},
    "GOOGL": {"skew": -0.108262, "exkurt": 3.010886, "tail3_ratio": 4.795995},
    "PLTR": {"skew": 0.560888, "exkurt": 5.520757, "tail3_ratio": 5.164917},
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
def _load_sample() -> pd.DataFrame:
    assert SAMPLE_CSV.exists(), f"缺少冻结样本 {SAMPLE_CSV}，请先运行 scripts/fetch_sample.py"
    return pd.read_csv(SAMPLE_CSV, index_col=0, parse_dates=True)


def test_baseline_snapshot() -> None:
    df = _load_sample()
    assert set(BASELINE) <= set(df.columns)
    for ticker, base in BASELINE.items():
        r = df[ticker].dropna().to_numpy()
        tf = tail_freq(r, 3.0)
        ratio = tf["actual"] / tf["theory"]
        assert math.isclose(skewness(r), base["skew"], rel_tol=0, abs_tol=BASELINE_TOL)
        assert math.isclose(excess_kurtosis(r), base["exkurt"], rel_tol=0, abs_tol=BASELINE_TOL)
        assert math.isclose(ratio, base["tail3_ratio"], rel_tol=0, abs_tol=BASELINE_TOL)


def test_sample_is_fat_tailed() -> None:
    # 验收：样本超额峰度普遍 > 0（肥尾）
    df = _load_sample()
    for ticker in BASELINE:
        r = df[ticker].dropna().to_numpy()
        assert excess_kurtosis(r) > 0.0, f"{ticker} 超额峰度应 > 0"


def test_three_sigma_tail_excess() -> None:
    # 验收：3σ 以外实测显著高于正态理论值（观测 3.3–5.2x，量级与课程 ~6x 一致）
    df = _load_sample()
    for ticker in BASELINE:
        r = df[ticker].dropna().to_numpy()
        tf = tail_freq(r, 3.0)
        ratio = tf["actual"] / tf["theory"]
        assert ratio > 3.0, f"{ticker} 3σ 实测/理论比应显著 > 1，实际 {ratio:.2f}x"
