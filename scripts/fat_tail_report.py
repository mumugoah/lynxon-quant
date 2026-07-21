"""z02 肥尾探针：对正式冻结 OHLCV 宇宙逐只计算尾部度量。"""

from __future__ import annotations

from pathlib import Path

from data import load_universe
from metrics import log_returns
from metrics.distribution import excess_kurtosis, skewness, tail_freq

ROOT = Path(__file__).resolve().parents[1]
OUT_MD = ROOT / "samples" / "fat_tail_report.md"
K = 3.0


def main() -> None:
    universe = load_universe()

    header = f"| 股票 | N | 偏度 | 超额峰度 | {K:.0f}σ 实测 | {K:.0f}σ 理论 | 实测/理论 |"
    sep = "|---|---|---|---|---|---|---|"
    lines = [header, sep]
    for series in universe.series:
        r = log_returns(series.closes)
        sk = skewness(r)
        ek = excess_kurtosis(r)
        tf = tail_freq(r, K)
        ratio = tf["actual"] / tf["theory"]
        lines.append(
            f"| {series.ticker} | {len(r)} | {sk:+.4f} | {ek:+.4f} | "
            f"{tf['actual']:.4%} | {tf['theory']:.4%} | {ratio:.2f}x |"
        )

    table = "\n".join(lines)
    report = (
        "# 样本肥尾体检\n\n"
        f"样本：{', '.join(universe.tickers)}（正式冻结的前复权 OHLCV 对数日收益）\n\n"
        f"{table}\n"
    )
    OUT_MD.write_text(report, encoding="utf-8")
    print(table)
    print(f"\nwrote {OUT_MD}")


if __name__ == "__main__":
    main()
