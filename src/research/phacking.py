"""p-hacking 演示器：在纯噪声上「制造显著」，量化虚假发现率。

在零 edge（真实均值恒为 0）的数据上批量做单样本 t 检验，展示：

- 不做校正时，约有 ``α`` 比例的序列会被判为「显著」（α = 0.05 时 ≈ 5%）；
- 试验次数 ``M`` 增大时，**绝对**假阳性数近似线性增长（≈ α·M）；
- Bonferroni 把门槛收紧到 ``α/M`` 后，假阳性被压回接近 0；
- Benjamini–Hochberg（BH）控制 FDR，在全真零假设下也显著压低假阳性。

所有随机性由 ``seed`` 控制，固定种子可复现。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import numpy.typing as npt
from scipy import stats

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


class FDRRates(TypedDict):
    """三种门槛下的假阳性比例（相对试验数 M）。"""

    raw: float
    bonferroni: float
    bh: float


@dataclass(frozen=True)
class FDRReport:
    """一次 p-hacking 演示的完整结果。"""

    m: int
    n: int
    alpha: float
    seed: int
    sigma: float
    p_values: FloatArray
    n_significant_raw: int
    n_significant_bonferroni: int
    n_significant_bh: int
    rates: FDRRates

    @property
    def rate_raw(self) -> float:
        return self.rates["raw"]

    @property
    def rate_bonferroni(self) -> float:
        return self.rates["bonferroni"]

    @property
    def rate_bh(self) -> float:
        return self.rates["bh"]


def generate_noise(
    m: int,
    n: int,
    *,
    sigma: float = 1.0,
    seed: int = 0,
) -> FloatArray:
    """生成 ``M`` 条独立纯噪声「收益序列」。

    每条序列长度 ``N``，独立同分布 ``N(0, σ²)``，均值为 0（零 edge）。
    返回形状 ``(M, N)`` 的数组。
    """
    if m < 1 or n < 2:
        raise ValueError("需要 m >= 1 且 n >= 2（t 检验至少 2 个观测）")
    if sigma <= 0:
        raise ValueError("sigma 必须 > 0")
    rng = np.random.default_rng(seed)
    return rng.normal(loc=0.0, scale=sigma, size=(m, n)).astype(np.float64)


def ttest_mean_zero(series: npt.ArrayLike) -> float:
    """单样本 t 检验：H0 为均值 = 0，返回双侧 p 值。

    委托 ``scipy.stats.ttest_1samp``；样本标准差为 0 时约定返回 1.0
    （无法拒绝，也避免 scipy 在零方差时的精度警告）。
    """
    r = np.asarray(series, dtype=np.float64)
    if r.ndim != 1 or r.size < 2:
        raise ValueError("series 必须是长度 >= 2 的一维序列")
    if float(np.std(r, ddof=1)) == 0.0:
        return 1.0
    result = stats.ttest_1samp(r, popmean=0.0, alternative="two-sided")
    return float(result.pvalue)


def batch_pvalues(series: npt.ArrayLike) -> FloatArray:
    """对 ``(M, N)`` 的多条序列逐条做均值 ≠ 0 的 t 检验，返回长度 M 的 p 值向量。"""
    x = np.asarray(series, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("series 必须是形状 (M, N) 的二维数组")
    _m, n = x.shape
    if n < 2:
        raise ValueError("每条序列长度 n 必须 >= 2")
    # 向量化：t = mean / (std/sqrt(n))，双侧 p = 2 * P(T_{n-1} > |t|)
    means = x.mean(axis=1)
    stds = x.std(axis=1, ddof=1)
    # 全零序列 std=0 → p=1（无法拒绝）
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = means / (stds / np.sqrt(n))
    t_stat = np.where(np.isfinite(t_stat), t_stat, 0.0)
    p = np.asarray(2.0 * stats.t.sf(np.abs(t_stat), df=n - 1), dtype=np.float64)
    return p


def significant_raw(p_values: npt.ArrayLike, alpha: float = 0.05) -> BoolArray:
    """未校正：``p < α`` 即判显著。"""
    p = np.asarray(p_values, dtype=np.float64)
    return p < alpha


def significant_bonferroni(p_values: npt.ArrayLike, alpha: float = 0.05) -> BoolArray:
    """Bonferroni：门槛收紧为 ``α / M``。"""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.array([], dtype=bool)
    return p < (alpha / m)


def significant_bh(p_values: npt.ArrayLike, alpha: float = 0.05) -> BoolArray:
    """Benjamini–Hochberg（BH）FDR 控制。

    将 p 值升序排列后，取满足 ``p_(k) <= (k/M)·α`` 的最大 k，
    拒绝排名 1..k 的假设；若无则全部不拒绝。
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.array([], dtype=bool)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    thresholds = (np.arange(1, m + 1, dtype=np.float64) / m) * alpha
    below = ranked <= thresholds
    rejected = np.zeros(m, dtype=bool)
    if np.any(below):
        k = int(np.max(np.nonzero(below)[0]))  # 最大满足条件的 0-based 排名
        rejected[order[: k + 1]] = True
    return rejected


def run_phacking(
    m: int,
    n: int,
    *,
    alpha: float = 0.05,
    sigma: float = 1.0,
    seed: int = 0,
) -> FDRReport:
    """完整演示：生成噪声 → 批量 t 检验 → 原始 / Bonferroni / BH 三列 FDR 对照。

    在零 edge 下，``rates["raw"]`` 应接近 ``α``；Bonferroni / BH 应显著更低。
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha 必须在 (0, 1) 内")
    noise = generate_noise(m, n, sigma=sigma, seed=seed)
    p_values = batch_pvalues(noise)

    sig_raw = significant_raw(p_values, alpha)
    sig_bonf = significant_bonferroni(p_values, alpha)
    sig_bh = significant_bh(p_values, alpha)

    n_raw = int(sig_raw.sum())
    n_bonf = int(sig_bonf.sum())
    n_bh = int(sig_bh.sum())

    return FDRReport(
        m=m,
        n=n,
        alpha=alpha,
        seed=seed,
        sigma=sigma,
        p_values=p_values,
        n_significant_raw=n_raw,
        n_significant_bonferroni=n_bonf,
        n_significant_bh=n_bh,
        rates={
            "raw": n_raw / m,
            "bonferroni": n_bonf / m,
            "bh": n_bh / m,
        },
    )


def format_fdr_report(report: FDRReport) -> str:
    """把 FDR 报告格式化为可读的对照表（Markdown）。"""
    lines = [
        "# p-hacking 演示：零 edge 上的假显著",
        "",
        f"设定：M={report.m} 条独立噪声序列，每条 N={report.n}，"
        f"σ={report.sigma}，α={report.alpha}，seed={report.seed}。",
        "",
        "真实均值恒为 0（无 edge）。对每条做单样本 t 检验 H₀: μ=0。",
        "",
        "| 校正方式 | 显著条数 | 假阳性比例 | 说明 |",
        "|---|---|---|---|",
        (
            f"| 未校正 (p < α) | {report.n_significant_raw} | "
            f"{report.rate_raw:.2%} | 理论期望 ≈ α = {report.alpha:.0%} |"
        ),
        (
            f"| Bonferroni (p < α/M) | {report.n_significant_bonferroni} | "
            f"{report.rate_bonferroni:.2%} | 门槛 = {report.alpha / report.m:.2e} |"
        ),
        (
            f"| BH (FDR) | {report.n_significant_bh} | "
            f"{report.rate_bh:.2%} | Benjamini–Hochberg |"
        ),
        "",
        (
            f"**结论**：在零 edge 数据上，未校正挖出了 "
            f"**{report.rate_raw:.1%}** 的假显著"
            f"（{report.n_significant_raw}/{report.m}）；"
            f"Bonferroni 后降到 **{report.rate_bonferroni:.2%}**"
            f"（{report.n_significant_bonferroni} 条）。"
        ),
        "",
        (
            f"绝对假阳性数随试验数近似线性：期望 ≈ α·M = "
            f"{report.alpha * report.m:.1f}，本演示 raw = {report.n_significant_raw}。"
        ),
        "",
    ]
    return "\n".join(lines)
