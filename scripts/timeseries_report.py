"""真实 AI 股收益 vs 合成随机游走：时间序列诊断对照表。

读取 samples/ai_daily_returns.csv（与 z02 同一冻结样本），
对每只股票与一条同长度合成 RW 输出：
收益 ACF 最大绝对值 / 是否随机游走样 / |r| ACF 均值（波动聚集）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from research.timeseries import SeriesDiagnosis, diagnose_returns, synthetic_random_walk

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "samples" / "ai_daily_returns.csv"
OUT_MD = ROOT / "samples" / "timeseries_report.md"
MAX_LAG = 10
SEED = 42


def main() -> None:
    df = pd.read_csv(CSV, index_col=0, parse_dates=True)
    n_ret = len(df)

    # 同长度收益的合成随机游走（价格长度 = 收益长度 + 1）
    synth_prices = synthetic_random_walk(n=n_ret + 1, sigma=0.02, seed=SEED)
    synth = diagnose_returns(np.diff(synth_prices), name="SYNTH_RW", max_lag=MAX_LAG)

    rows: list[str] = []
    header = (
        f"| 序列 | N | 收益 ACF max‖ρ‖ | 随机游走样? | "
        f"abs(r) ACF 均值 (lag1–{MAX_LAG}) |"
    )
    sep = "|---|---|---|---|---|"
    rows.append(header)
    rows.append(sep)

    def fmt(d: SeriesDiagnosis) -> str:
        rw = "是" if d.random_walk_like else "否"
        return (
            f"| {d.name} | {d.n} | {d.acf_max_abs:.4f} | {rw} | "
            f"{d.vol_cluster_mean:+.4f} |"
        )

    for col in df.columns:
        r = df[col].dropna().to_numpy(dtype=np.float64)
        rows.append(fmt(diagnose_returns(r, name=str(col), max_lag=MAX_LAG)))
    rows.append(fmt(synth))

    table = "\n".join(rows)
    period = f"{df.index.min().date()} — {df.index.max().date()}"
    report = "\n".join(
        [
            "# 真实 vs 合成随机游走：时间序列诊断",
            "",
            f"样本：{', '.join(df.columns)}（未复权对数日收益，与 z02 冻结 CSV 同一份）。",
            f"区间：{period}。max_lag={MAX_LAG}，合成 RW seed={SEED}，σ=0.02。",
            "",
            table,
            "",
            "## 读表",
            "",
            "- **收益 ACF max‖ρ‖**：收益自相关强度；随机游走下应接近 0（落在噪声带内）。",
            "- **随机游走样?**：`is_random_walk_like`（Bonferroni 带宽，超出阶数阈值=0）。",
            "- **abs(r) ACF 均值**：波动聚集强度；合成 RW 接近 0，真实股票通常明显更大。",
            "",
            (
                f"**对照**：合成 RW vol_cluster_mean={synth.vol_cluster_mean:+.4f}，"
                f"random_walk_like={synth.random_walk_like}。"
            ),
            "",
        ]
    )
    OUT_MD.write_text(report, encoding="utf-8")
    print(report)
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
