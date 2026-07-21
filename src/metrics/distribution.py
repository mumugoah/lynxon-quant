"""收益分布探针：直方图、偏度、超额峰度、尾部频率。

用于量化收益序列的"肥尾"程度。约定如下：

- 偏度与超额峰度采用**总体标准化矩**（中心矩除以 N），与
  ``scipy.stats.skew`` / ``scipy.stats.kurtosis`` 的默认口径（``bias=True``）一致；
  正态分布的超额峰度基准为 0，超额峰度 > 0 即为肥尾。
- 这一总体口径（除以 N）与 ``metrics.vol`` 的样本口径（``ddof=1``）是两套
  独立约定，互不混用：标准化矩用总体口径，``vol`` 用样本口径。
- ``tail_freq`` 以样本标准差（``ddof=1``）界定 kσ 边界，统计 ``|r - μ| > kσ``
  的实测占比，并给出正态理论值 ``2·(1 - Φ(k))`` 作对照。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TypedDict

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
ArrayLike = Sequence[float] | npt.NDArray[np.float64]


class Histogram(TypedDict):
    """直方图结果：``edges`` 长度比 ``counts`` 多 1。"""

    edges: FloatArray
    counts: IntArray


class TailFreq(TypedDict):
    """尾部频率结果：实测占比与正态理论占比。"""

    actual: float
    theory: float


def histogram(returns: ArrayLike, bins: int) -> Histogram:
    """把收益序列分到 ``bins`` 个等宽区间，返回边界与计数。"""
    r = np.asarray(returns, dtype=np.float64)
    counts, edges = np.histogram(r, bins=bins)
    return {"edges": edges.astype(np.float64), "counts": counts.astype(np.int64)}


def skewness(returns: ArrayLike) -> float:
    """偏度：标准化三阶矩 ``m3 / m2**1.5``（总体口径，除以 N）。

    正态分布的偏度为 0；负偏表示左尾更长（暴跌更极端）。
    """
    r = np.asarray(returns, dtype=np.float64)
    d = r - r.mean()
    m2 = float(np.mean(d**2))
    m3 = float(np.mean(d**3))
    return m3 / m2**1.5


def excess_kurtosis(returns: ArrayLike) -> float:
    """超额峰度：标准化四阶矩减 3，``m4 / m2**2 - 3``（总体口径，除以 N）。

    正态分布为 0；> 0 即为肥尾（极端收益比正态更频繁）。
    """
    r = np.asarray(returns, dtype=np.float64)
    d = r - r.mean()
    m2 = float(np.mean(d**2))
    m4 = float(np.mean(d**4))
    return m4 / m2**2 - 3.0


def tail_freq(returns: ArrayLike, k: float) -> TailFreq:
    """±kσ 以外的实测占比，对照正态理论值。

    ``actual``：``|r - μ| > kσ`` 的样本占比（σ 取样本标准差 ``ddof=1``）。
    ``theory``：正态分布下的理论占比 ``2·(1 - Φ(k)) = erfc(k / √2)``。
    """
    r = np.asarray(returns, dtype=np.float64)
    mu = float(r.mean())
    sigma = float(r.std(ddof=1))
    actual = float(np.mean(np.abs(r - mu) > k * sigma))
    theory = math.erfc(k / math.sqrt(2.0))
    return {"actual": actual, "theory": theory}
