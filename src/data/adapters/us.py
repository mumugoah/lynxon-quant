"""美股冻结源的字段映射。"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import ClassVar

from data.schema import OHLCV, MarketDataAdapter


class USMarketDataAdapter(MarketDataAdapter):
    """将美股原始字段映射为统一 OHLCV，并标记为 USD。"""

    market = "US"
    currency = "USD"
    field_map: ClassVar[dict[str, str]] = {
        "date": "Date",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Adjusted Close",
        "volume": "Volume",
    }

    def adapt(self, ticker: str, row: Mapping[str, str], *, lot_size: int = 1) -> OHLCV:
        del lot_size  # 美股源的成交量已是股数。
        fields = self.field_map
        return OHLCV(
            ticker=ticker,
            date=date.fromisoformat(row[fields["date"]]),
            open=float(row[fields["open"]]),
            high=float(row[fields["high"]]),
            low=float(row[fields["low"]]),
            close=float(row[fields["close"]]),
            volume=int(float(row[fields["volume"]])),
            currency=self.currency,
            adjusted=True,
        )
