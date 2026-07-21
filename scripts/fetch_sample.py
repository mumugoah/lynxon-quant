"""旧 z02 临时样本的再生成脚本（不再被探针、报告或测试读取）。

它保留仅用于追溯迁移前的未复权基线；正式数据入口是
``scripts/build_frozen_data.py`` 与 ``data.load_series``。

不应在正常研究或测试中运行本脚本。
逐只干净下载 + 自适应退避重试，限流解除即成功（不做固定盲等）。

未复权说明：取 ``auto_adjust=False`` 的 ``Close``（已拆股调整、未分红复权），
会保留除息日的"假跳空"，因而不能替代正式数据。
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
