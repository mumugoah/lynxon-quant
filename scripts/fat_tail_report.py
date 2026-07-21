"""样本肥尾体检：对冻结样本逐只计算偏度 / 超额峰度 / 3σ 实测占比与理论比，
打印对照表并写出 samples/fat_tail_report.md。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from metrics.distribution import excess_kurtosis, skewness, tail_freq

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "samples" / "ai_daily_returns.csv"
OUT_MD = ROOT / "samples" / "fat_tail_report.md"
K = 3.0


def main() -> None:
    df = pd.read_csv(CSV, index_col=0, parse_dates=True)

    header = f"| 股票 | N | 偏度 | 超额峰度 | {K:.0f}σ 实测 | {K:.0f}σ 理论 | 实测/理论 |"
    sep = "|---|---|---|---|---|---|---|"
    lines = [header, sep]
    for t in df.columns:
        r = df[t].dropna().to_numpy()
        sk = skewness(r)
        ek = excess_kurtosis(r)
        tf = tail_freq(r, K)
        ratio = tf["actual"] / tf["theory"]
        lines.append(
            f"| {t} | {len(r)} | {sk:+.4f} | {ek:+.4f} | "
            f"{tf['actual']:.4%} | {tf['theory']:.4%} | {ratio:.2f}x |"
        )

    table = "\n".join(lines)
    report = f"# 样本肥尾体检\n\n样本：{', '.join(df.columns)}（未复权对数日收益）\n\n{table}\n"
    OUT_MD.write_text(report, encoding="utf-8")
    print(table)
    print(f"\nwrote {OUT_MD}")


if __name__ == "__main__":
    main()
