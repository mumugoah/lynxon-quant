"""可信赖的收益与风险指标。

通用约定：

- *价格* / *净值* 序列长度为 N，对应的 *收益率* 序列长度为 N-1。
- 标准差一律按样本口径计算（``ddof=1``，即除以 N-1）。
- 年化以 252 个交易日为基准：波动率按 ``sqrt(252)`` 缩放，
  夏普比率同样按 ``sqrt(252)`` 缩放。
- ``returns`` 与 ``log_returns`` 严格区分：任何需要可加性的场景
  一律使用 ``log_returns``，绝不对简单收益率直接求和。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

TRADING_DAYS = 252

FloatArray = npt.NDArray[np.float64]
ArrayLike = Sequence[float] | npt.NDArray[np.float64]


def returns(prices: ArrayLike) -> FloatArray:
    """简单（算术）收益率：``r_t = p_t / p_{t-1} - 1``。

    输入长度为 N 的价格序列，返回长度为 N-1 的收益率序列。
    """
    p = np.asarray(prices, dtype=np.float64)
    return p[1:] / p[:-1] - 1.0


def log_returns(prices: ArrayLike) -> FloatArray:
    """对数收益率：``r_t = ln(p_t / p_{t-1})``。

    输入长度为 N 的价格序列，返回长度为 N-1 的收益率序列。
    对数收益率具有可加性：整段累加和等于 ``ln(p_last / p_first)``。
    """
    p = np.asarray(prices, dtype=np.float64)
    return np.log(p[1:] / p[:-1])


def vol(rets: ArrayLike, annualize: bool = True) -> float:
    """收益率序列的标准差（样本口径，``ddof=1``）。

    ``annualize`` 为 True（默认）时，按 ``sqrt(252)`` 年化。
    """
    r = np.asarray(rets, dtype=np.float64)
    sd = float(np.std(r, ddof=1))
    if annualize:
        sd *= math.sqrt(TRADING_DAYS)
    return sd


def sharpe(rets: ArrayLike, rf: float = 0.0) -> float:
    """收益率序列的年化夏普比率。

    ``rf`` 为每期无风险收益率（默认 0），逐期从收益中扣除。
    计算式：``mean(excess) / std(excess) * sqrt(252)``，标准差取样本口径（``ddof=1``）。
    """
    r = np.asarray(rets, dtype=np.float64)
    excess = r - rf
    mean_excess = float(np.mean(excess))
    sd = float(np.std(excess, ddof=1))
    return mean_excess / sd * math.sqrt(TRADING_DAYS)


def max_drawdown(equity: ArrayLike) -> float:
    """净值序列的最大回撤。

    返回峰值到谷底的最大跌幅，以小数表示（<= 0）。
    单调不下降的净值序列返回 0.0。
    """
    e = np.asarray(equity, dtype=np.float64)
    running_peak = np.maximum.accumulate(e)
    drawdown = e / running_peak - 1.0
    return float(np.min(drawdown))
