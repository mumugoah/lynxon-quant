"""src/research/phacking 的测试。

验收：
1. 固定种子下，未校正假阳性比例落在 α ± 容差内（大 M 收敛到 5%）；
2. Bonferroni 校正后假阳性显著下降；
3. 随试验数 M 增多，绝对假阳性数近似线性增长（≈ α·M）。

类型：项目通过 dev 依赖 ``scipy-stubs`` 补齐 SciPy 注解，
可直接使用 ``TtestResult.pvalue`` 做交叉验证。
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from research.phacking import (
    batch_pvalues,
    generate_noise,
    run_phacking,
    significant_bh,
    significant_bonferroni,
    significant_raw,
    ttest_mean_zero,
)

ALPHA = 0.05
# 大 M 下二项比例 se ≈ sqrt(0.05*0.95/M)；M=2000 时 se≈0.5%，±1.5% 约 3σ
RATE_TOL = 0.015
SEED = 42


def test_generate_noise_shape_and_seed() -> None:
    a = generate_noise(10, 50, sigma=0.02, seed=SEED)
    b = generate_noise(10, 50, sigma=0.02, seed=SEED)
    c = generate_noise(10, 50, sigma=0.02, seed=SEED + 1)
    assert a.shape == (10, 50)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_ttest_mean_zero_matches_scipy() -> None:
    rng = np.random.default_rng(0)
    r = rng.normal(0.0, 1.0, size=100)
    expected = float(stats.ttest_1samp(r, popmean=0.0).pvalue)
    assert math.isclose(ttest_mean_zero(r), expected, rel_tol=0, abs_tol=1e-12)


def test_ttest_mean_zero_symmetric_is_one() -> None:
    r = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert math.isclose(ttest_mean_zero(r), 1.0, rel_tol=0, abs_tol=1e-12)


def test_ttest_mean_zero_zero_variance() -> None:
    # 样本标准差为 0 时约定返回 1.0（无法拒绝）
    assert ttest_mean_zero(np.zeros(5)) == 1.0
    assert ttest_mean_zero(np.ones(5)) == 1.0


def test_batch_pvalues_match_per_series() -> None:
    noise = generate_noise(20, 60, seed=1)
    p_batch = batch_pvalues(noise)
    p_loop = np.array([ttest_mean_zero(noise[i]) for i in range(20)], dtype=np.float64)
    np.testing.assert_allclose(p_batch, p_loop, atol=1e-12)


def test_raw_false_positive_rate_near_alpha() -> None:
    # 固定种子：纯噪声上 raw 假阳性比例 ≈ 5%
    report = run_phacking(m=2000, n=100, alpha=ALPHA, seed=SEED)
    assert abs(report.rate_raw - ALPHA) <= RATE_TOL, (
        f"raw FPR={report.rate_raw:.4f} 应落在 {ALPHA}±{RATE_TOL}"
    )


def test_bonferroni_reduces_false_positives() -> None:
    report = run_phacking(m=2000, n=100, alpha=ALPHA, seed=SEED)
    # Bonferroni 后比例应显著低于 raw，且接近 0
    assert report.rate_bonferroni < report.rate_raw * 0.2
    assert report.n_significant_bonferroni < report.n_significant_raw
    assert report.rate_bonferroni < 0.005  # M 大时 α/M 极严，几乎无显著


def test_bh_also_controls_under_global_null() -> None:
    report = run_phacking(m=2000, n=100, alpha=ALPHA, seed=SEED)
    # 全真零假设下 BH 也应压低假阳性（相对 raw）
    assert report.rate_bh < report.rate_raw
    assert report.n_significant_bh <= report.n_significant_raw


def test_absolute_false_positives_grow_linearly_with_m() -> None:
    # 固定种子族：不同 M 下 raw 显著数 ≈ α·M（线性）
    seed = SEED
    counts: list[tuple[int, int]] = []
    for m in (200, 500, 1000, 2000):
        report = run_phacking(m=m, n=80, alpha=ALPHA, seed=seed)
        counts.append((m, report.n_significant_raw))
        # 单点也要靠近 α·M（宽松容差：二项波动 + 有限样本）
        expected = ALPHA * m
        assert abs(report.n_significant_raw - expected) <= max(12, 0.03 * m), (
            f"M={m}: raw count={report.n_significant_raw}, expected≈{expected:.0f}"
        )

    # 斜率：count/M 各点接近 α（线性增长的等价表述）
    rates = [c / m for m, c in counts]
    assert all(abs(r - ALPHA) <= 0.03 for r in rates)
    # 绝对数随 M 增长（量级与 M 同比）
    first_m, first_c = counts[0]
    last_m, last_c = counts[-1]
    assert last_c > first_c
    assert last_c / first_c > (last_m / first_m) * 0.5


def test_significant_helpers_consistency() -> None:
    p = np.array([0.001, 0.04, 0.06, 0.2])
    raw = significant_raw(p, alpha=0.05)
    assert raw.tolist() == [True, True, False, False]
    # Bonferroni: α/4 = 0.0125 → 仅 0.001
    bonf = significant_bonferroni(p, alpha=0.05)
    assert bonf.tolist() == [True, False, False, False]
    # BH 在小集合上至少拒绝最小 p
    bh = significant_bh(p, alpha=0.05)
    assert bool(bh[0])
    assert not bool(bh[3])
