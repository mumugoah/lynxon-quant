"""一次性生成正式、已复权的 AI 股票 OHLCV 冻结数据集。

该脚本仅在人工更新数据快照时运行；应用、报告和测试只读取提交后的
``data/frozen``，绝不在运行时访问网络。Yahoo 的 ``Adj Close / Close`` 因子
会同时作用于 OHLC，消除现金分红日未复权 close 造成的假跳空。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "frozen"
START = "2021-01-01"
END = "2025-01-01"

# 芯片 / 设备、云平台、AI 应用；港股 volume 在冻结源中转换为手数。
INSTRUMENTS: tuple[dict[str, object], ...] = (
    {"ticker": "NVDA", "market": "US", "category": "semiconductor"},
    {"ticker": "AMD", "market": "US", "category": "semiconductor"},
    {"ticker": "AVGO", "market": "US", "category": "semiconductor"},
    {"ticker": "INTC", "market": "US", "category": "semiconductor"},
    {"ticker": "MU", "market": "US", "category": "memory"},
    {"ticker": "TSM", "market": "US", "category": "foundry"},
    {"ticker": "ASML", "market": "US", "category": "equipment"},
    {"ticker": "AMAT", "market": "US", "category": "equipment"},
    {"ticker": "LRCX", "market": "US", "category": "equipment"},
    {"ticker": "KLAC", "market": "US", "category": "equipment"},
    {"ticker": "QCOM", "market": "US", "category": "semiconductor"},
    {"ticker": "MSFT", "market": "US", "category": "cloud"},
    {"ticker": "GOOGL", "market": "US", "category": "cloud"},
    {"ticker": "AMZN", "market": "US", "category": "cloud"},
    {"ticker": "ORCL", "market": "US", "category": "cloud"},
    {"ticker": "PLTR", "market": "US", "category": "ai_application"},
    {"ticker": "SNOW", "market": "US", "category": "data_cloud"},
    {"ticker": "DDOG", "market": "US", "category": "observability"},
    {"ticker": "0700.HK", "market": "HK", "category": "platform", "lot_size": 100},
    {"ticker": "9988.HK", "market": "HK", "category": "cloud", "lot_size": 100},
    {"ticker": "3690.HK", "market": "HK", "category": "ai_application", "lot_size": 100},
    {"ticker": "1810.HK", "market": "HK", "category": "device", "lot_size": 200},
    {"ticker": "0981.HK", "market": "HK", "category": "foundry", "lot_size": 1000},
    {"ticker": "1347.HK", "market": "HK", "category": "foundry", "lot_size": 1000},
    {"ticker": "9618.HK", "market": "HK", "category": "platform", "lot_size": 50},
    {"ticker": "9999.HK", "market": "HK", "category": "ai_application", "lot_size": 100},
    {"ticker": "1024.HK", "market": "HK", "category": "ai_application", "lot_size": 100},
    {"ticker": "9888.HK", "market": "HK", "category": "ai_application", "lot_size": 100},
)


def _download(ticker: str) -> pd.DataFrame:
    for attempt in range(3):
        frame = yf.download(
            ticker, start=START, end=END, auto_adjust=False, progress=False, threads=False
        )
        if not frame.empty:
            if isinstance(frame.columns, pd.MultiIndex):
                frame.columns = frame.columns.get_level_values(0)
            return frame.dropna(subset=["Open", "High", "Low", "Close", "Adj Close", "Volume"])
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"无法下载 {ticker}")


def _adjust(frame: pd.DataFrame) -> pd.DataFrame:
    factor = frame["Adj Close"] / frame["Close"]
    return pd.DataFrame(
        {
            "open": frame["Open"] * factor,
            "high": frame["High"] * factor,
            "low": frame["Low"] * factor,
            "close": frame["Adj Close"],
            "volume": frame["Volume"].round().astype("int64"),
        },
        index=frame.index,
    )


def _write_instrument(instrument: dict[str, object]) -> dict[str, object]:
    ticker = str(instrument["ticker"])
    adjusted = _adjust(_download(ticker))
    file_name = f"{ticker.replace('.', '_')}.csv"
    target = OUT / file_name
    if instrument["market"] == "HK":
        lot_size = int(instrument["lot_size"])
        frozen = pd.DataFrame(
            {
                "trade_date": adjusted.index.strftime("%Y-%m-%d"),
                "open_price": adjusted["open"].to_numpy(),
                "high_price": adjusted["high"].to_numpy(),
                "low_price": adjusted["low"].to_numpy(),
                "close_adjusted": adjusted["close"].to_numpy(),
                "volume_lots": adjusted["volume"].to_numpy() / lot_size,
            }
        )
    else:
        frozen = pd.DataFrame(
            {
                "Date": adjusted.index.strftime("%Y-%m-%d"),
                "Open": adjusted["open"].to_numpy(),
                "High": adjusted["high"].to_numpy(),
                "Low": adjusted["low"].to_numpy(),
                "Adjusted Close": adjusted["close"].to_numpy(),
                "Volume": adjusted["volume"].to_numpy(),
            }
        )
    frozen.to_csv(target, index=False, float_format="%.8f")
    return {**instrument, "file": file_name, "rows": len(frozen)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    instruments = []
    for instrument in INSTRUMENTS:
        print(f"下载并冻结 {instrument['ticker']} …")
        instruments.append(_write_instrument(instrument))
        time.sleep(0.5)
    manifest = {
        "version": 1,
        "name": "frozen-ai-hk-us-ohlcv-2021-2024",
        "source": "Yahoo Finance via yfinance; downloaded once by this script",
        "price_adjustment": "OHLC multiplied by Adj Close / Close (split and dividend adjusted)",
        "start": START,
        "end_exclusive": END,
        "instruments": instruments,
    }
    (OUT / "universe.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"冻结完成：{OUT}")


if __name__ == "__main__":
    main()
