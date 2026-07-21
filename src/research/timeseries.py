"""时间序列诊断：自相关、随机游走检验、波动聚集。

用于对比「真实收益」与「合成随机游走」：

- 随机游走（或有效市场弱式）下，**收益**近似白噪声 → ACF 应落在噪声带内；
- 真实资产常出现 **波动聚集**：``|r_t|`` 或 ``r_t²`` 仍有显著正自相关。

ACF 采用有偏估计（分母 ``N``，而非 ``N-k``），保证 ``|ρ̂|`` 更稳地落在 ``[-1, 1]``。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats

FloatArray = npt.NDArray[np.float64]
ArrayLike = Sequence[float] | npt.NDArray[np.float64]


def acf(series: ArrayLike, max_lag: int) -> FloatArray:
    """样本自相关 ``ρ̂_1, …, ρ̂_{max_lag}``（有偏：协方差分母用 ``N``）。

    ``ρ̂_k = c_k / c_0``，其中
    ``c_k = (1/N) Σ_{t=k}^{N-1} (x_t - μ)(x_{t-k} - μ)``，
    ``μ`` 为全样本均值。
    """
    x = np.asarray(series, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("series 必须是一维序列")
    n = int(x.size)
    if max_lag < 1:
        raise ValueError("max_lag 必须 >= 1")
    if n <= max_lag:
        raise ValueError(f"序列长度 N={n} 必须 > max_lag={max_lag}")

    mu = float(x.mean())
    d = x - mu
    c0 = float(np.dot(d, d) / n)
    if c0 == 0.0:
        return np.zeros(max_lag, dtype=np.float64)

    out = np.empty(max_lag, dtype=np.float64)
    for k in range(1, max_lag + 1):
        ck = float(np.dot(d[k:], d[:-k]) / n)
        out[k - 1] = ck / c0
    return out


def confidence_band(n: int, alpha: float = 0.05) -> float:
    """渐近白噪声 ACF 置信半宽：``z_{α/2} / √n``。

    默认 ``α=0.05`` → ``≈ 1.96 / √n``。``n`` 为序列长度。
    """
    if n < 1:
        raise ValueError("n 必须 >= 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha 必须在 (0, 1) 内")
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return z / math.sqrt(n)


def is_random_walk_like(
    returns: ArrayLike,
    max_lag: int = 10,
    *,
    alpha: float = 0.05,
) -> bool:
    """收益是否「像随机游走」（收益近似白噪声）。

    计算收益 ACF 前 ``max_lag`` 阶；带宽对 ``max_lag`` 个滞后做 Bonferroni：
    单侧门槛水平 ``α / max_lag``（双侧 ``z`` 用 ``α / (2·max_lag)``），
    半宽 ``z / √N``。**超出带宽的滞后个数阈值 = 0**（任一阶显著则判否）。
    """
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 1 or r.size < 3:
        raise ValueError("returns 长度至少为 3")
    if max_lag < 1:
        raise ValueError("max_lag 必须 >= 1")

    rhos = acf(r, max_lag)
    # Bonferroni：整体水平 α，分到 max_lag 个检验
    z = float(stats.norm.ppf(1.0 - alpha / (2.0 * max_lag)))
    band = z / math.sqrt(int(r.size))
    n_exceed = int(np.sum(np.abs(rhos) > band))
    return n_exceed <= 0


def vol_clustering(returns: ArrayLike, max_lag: int = 10) -> FloatArray:
    """波动聚集：对 ``|r_t|`` 计算 ACF，返回 ``ρ̂_1 … ρ̂_{max_lag}``。

    强度常用各阶 ACF 的均值（或最大绝对值）衡量；白噪声下应接近 0，
    真实资产收益常显著为正。
    """
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 1:
        raise ValueError("returns 必须是一维序列")
    return acf(np.abs(r), max_lag)


def synthetic_random_walk(
    n: int,
    sigma: float = 1.0,
    seed: int = 0,
    *,
    p0: float = 100.0,
) -> FloatArray:
    """合成随机游走价格序列（长度 ``n``）。

    ``P_t = P_0 + Σ_{i=1}^{t} ε_i``，``ε ~ N(0, σ²)``，
    用 ``np.random.default_rng(seed)`` 固定可复现。
    对应收益可用 ``np.diff(prices)``（长度 ``n-1``）。
    """
    if n < 2:
        raise ValueError("n 必须 >= 2")
    if sigma <= 0:
        raise ValueError("sigma 必须 > 0")
    rng = np.random.default_rng(seed)
    shocks = rng.normal(loc=0.0, scale=sigma, size=n - 1)
    prices = np.empty(n, dtype=np.float64)
    prices[0] = p0
    prices[1:] = p0 + np.cumsum(shocks)
    return prices


@dataclass(frozen=True)
class SeriesDiagnosis:
    """单条收益序列的诊断摘要。"""

    name: str
    n: int
    acf_max_abs: float
    random_walk_like: bool
    vol_cluster_mean: float
    vol_cluster_acf: FloatArray
    return_acf: FloatArray


def diagnose_returns(
    returns: ArrayLike,
    name: str = "series",
    *,
    max_lag: int = 10,
    alpha: float = 0.05,
) -> SeriesDiagnosis:
    """对收益序列跑完整诊断。"""
    r = np.asarray(returns, dtype=np.float64)
    ret_acf = acf(r, max_lag)
    vol_acf = vol_clustering(r, max_lag)
    return SeriesDiagnosis(
        name=name,
        n=int(r.size),
        acf_max_abs=float(np.max(np.abs(ret_acf))),
        random_walk_like=is_random_walk_like(r, max_lag=max_lag, alpha=alpha),
        vol_cluster_mean=float(np.mean(vol_acf)),
        vol_cluster_acf=vol_acf,
        return_acf=ret_acf,
    )
