"""src/metrics 的测试：已知输入 → 已知输出，外加回归校验。

期望值一律用标准库（``math`` / ``statistics``）独立算出，而非调用被测函数本身，
因此这些用例是真正的交叉验证，而不是自我循环。
"""

from __future__ import annotations

import math
import statistics

import numpy as np

from metrics import log_returns, max_drawdown, returns, sharpe, vol

TOL = 1e-9


# --------------------------------------------------------------------------- #
# returns / log_returns：已知输入 → 已知输出
# --------------------------------------------------------------------------- #
def test_returns_known_values() -> None:
    prices = [100.0, 110.0, 105.0]
    # r1 = 110/100 - 1 = 0.10 ; r2 = 105/110 - 1 = -0.0454545...
    expected = [0.10, 105.0 / 110.0 - 1.0]
    np.testing.assert_allclose(returns(prices), expected, atol=TOL)


def test_log_returns_known_values() -> None:
    prices = [100.0, 110.0, 105.0]
    # ln(110/100), ln(105/110)
    expected = [math.log(110.0 / 100.0), math.log(105.0 / 110.0)]
    np.testing.assert_allclose(log_returns(prices), expected, atol=TOL)


def test_returns_length_is_n_minus_one() -> None:
    prices = [10.0, 11.0, 12.0, 13.0]
    assert len(returns(prices)) == len(prices) - 1
    assert len(log_returns(prices)) == len(prices) - 1


# --------------------------------------------------------------------------- #
# vol：已知输入 → 已知输出（样本标准差，ddof=1）
# --------------------------------------------------------------------------- #
def test_vol_matches_sample_std() -> None:
    rets = [0.01, -0.02, 0.03, -0.01, 0.02]
    sd = statistics.stdev(rets)  # 样本标准差，ddof=1
    assert math.isclose(vol(rets, annualize=False), sd, rel_tol=0, abs_tol=TOL)
    assert math.isclose(vol(rets, annualize=True), sd * math.sqrt(252), rel_tol=0, abs_tol=TOL)


# --------------------------------------------------------------------------- #
# sharpe：5 日收益序列，手算过程见下方注释
# --------------------------------------------------------------------------- #
def test_sharpe_hand_computed() -> None:
    rets = [0.01, -0.02, 0.03, -0.01, 0.02]
    #
    # 手算（rf = 0）：
    #   sum      = 0.01 - 0.02 + 0.03 - 0.01 + 0.02 = 0.03
    #   mean     = 0.03 / 5 = 0.006
    #   devs     = [0.004, -0.026, 0.024, -0.016, 0.014]
    #   sq devs  = [1.6e-5, 6.76e-4, 5.76e-4, 2.56e-4, 1.96e-4]
    #   sum sq   = 0.00172
    #   var(ddof=1) = 0.00172 / 4 = 0.00043
    #   std      = sqrt(0.00043) = 0.0207364414...
    #   sharpe_periodic = 0.006 / 0.0207364414 = 0.2893477...
    #   annualized      = 0.2893477 * sqrt(252) = 4.593477...
    #
    mean = statistics.mean(rets)  # 0.006
    sd = statistics.stdev(rets)  # 0.0207364414...
    expected = mean / sd * math.sqrt(252)  # ~4.5935
    assert math.isclose(sharpe(rets), expected, rel_tol=0, abs_tol=TOL)


def test_sharpe_with_risk_free() -> None:
    rets = [0.01, -0.02, 0.03, -0.01, 0.02]
    rf = 0.001
    excess = [r - rf for r in rets]
    expected = statistics.mean(excess) / statistics.stdev(excess) * math.sqrt(252)
    assert math.isclose(sharpe(rets, rf=rf), expected, rel_tol=0, abs_tol=TOL)


# --------------------------------------------------------------------------- #
# max_drawdown：净值序列，手算过程见下方注释
# --------------------------------------------------------------------------- #
def test_max_drawdown_hand_computed() -> None:
    equity = [100.0, 110.0, 105.0, 120.0, 90.0, 95.0]
    #
    # 手算：
    #   滚动峰值：100, 110, 110, 120, 120, 120
    #   回撤：      0,   0, -0.04545, 0, -0.25, -0.20833
    #   最大回撤出现在谷底 90 相对峰值 120：
    #       90 / 120 - 1 = -0.25
    #
    assert math.isclose(max_drawdown(equity), -0.25, rel_tol=0, abs_tol=TOL)


def test_max_drawdown_monotonic_is_zero() -> None:
    equity = [100.0, 101.0, 102.0, 103.0]
    assert max_drawdown(equity) == 0.0


def test_max_drawdown_is_non_positive() -> None:
    equity = [100.0, 90.0, 120.0, 80.0, 130.0]
    assert max_drawdown(equity) <= 0.0


# --------------------------------------------------------------------------- #
# 规格要求的回归校验
# --------------------------------------------------------------------------- #
def test_log_returns_additivity() -> None:
    # (a) sum(log_returns(prices)) == ln(prices[-1] / prices[0])
    prices = [100.0, 110.0, 105.0, 120.0, 130.0]
    lhs = float(np.sum(log_returns(prices)))
    rhs = math.log(prices[-1] / prices[0])
    assert math.isclose(lhs, rhs, rel_tol=0, abs_tol=TOL)


def test_vol_annualization_consistency() -> None:
    # (b) vol(log_returns(prices), False) * sqrt(252) == vol(log_returns(prices), True)
    prices = [100.0, 110.0, 105.0, 120.0, 130.0, 125.0]
    lr = log_returns(prices)
    lhs = vol(lr, annualize=False) * math.sqrt(252)
    rhs = vol(lr, annualize=True)
    assert math.isclose(lhs, rhs, rel_tol=0, abs_tol=TOL)
