"""一次性抓取脚本：用 yfinance 下载 AI 股未复权收盘价，计算对数日收益，
冻结为 samples/ai_daily_returns.csv（提交进仓库）。

测试与报告只读这份冻结 CSV，不联网。需要刷新数据时手动重跑本脚本即可。
逐只干净下载 + 自适应退避重试，限流解除即成功（不做固定盲等）。

未复权说明：取 ``auto_adjust=False`` 的 ``Close``（已拆股调整、未分红复权），
保留除息日的"假跳空"。z05 接入复权后的正式数据时，这部分假跳空被抹平，
超额峰度预期"略降"——这是朝真实肥尾的修正，不是退化。
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from metrics import log_returns

TICKERS = ["NVDA", "AMD", "MSFT", "GOOGL", "PLTR"]
START = "2021-01-01"
END = "2025-01-01"
RETRIES = 8
OUT = Path(__file__).resolve().parents[1] / "samples" / "ai_daily_returns.csv"


def fetch_close(ticker: str) -> pd.Series:
    """逐只下载未复权收盘价，自适应退避重试。"""
    for attempt in range(1, RETRIES + 1):
        try:
            df = yf.download(
                ticker, start=START, end=END, auto_adjust=False, progress=False, threads=False
            )
        except Exception as exc:
            print(f"  {ticker} 第 {attempt}/{RETRIES} 次异常：{exc}")
            df = None
        if df is not None and not df.empty:
            return df["Close"][ticker]
        wait = min(30 * attempt, 120)
        print(f"  {ticker} 第 {attempt}/{RETRIES} 次为空，{wait}s 后重试…")
        time.sleep(wait)
    raise RuntimeError(f"下载失败：{ticker}（Yahoo 限流，请稍后重跑）")


def main() -> None:
    closes: dict[str, pd.Series] = {}
    for t in TICKERS:
        print(f"下载 {t} …")
        closes[t] = fetch_close(t)
        time.sleep(2)

    close = pd.DataFrame(closes)[TICKERS].dropna()

    out = pd.DataFrame(index=close.index[1:])
    for t in TICKERS:
        out[t] = log_returns(close[t].to_numpy())

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, float_format="%.10f")
    print(f"\nwrote {OUT}  shape={out.shape}")
    print(out.tail(3))


if __name__ == "__main__":
    main()
