"""港股冻结源的字段映射。"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import ClassVar

from data.schema import OHLCV, MarketDataAdapter


class HKMarketDataAdapter(MarketDataAdapter):
    """将港股的手数成交量转成统一的股数成交量，并标记为 HKD。"""

    market = "HK"
    currency = "HKD"
    field_map: ClassVar[dict[str, str]] = {
        "date": "trade_date",
        "open": "open_price",
        "high": "high_price",
        "low": "low_price",
        "close": "close_adjusted",
        "volume": "volume_lots",
    }

    def adapt(self, ticker: str, row: Mapping[str, str], *, lot_size: int = 1) -> OHLCV:
        if lot_size <= 0:
            raise ValueError("lot_size 必须为正整数")
        fields = self.field_map
        volume = Decimal(row[fields["volume"]]) * Decimal(lot_size)
        return OHLCV(
            ticker=ticker,
            date=date.fromisoformat(row[fields["date"]]),
            open=float(row[fields["open"]]),
            high=float(row[fields["high"]]),
            low=float(row[fields["low"]]),
            close=float(row[fields["close"]]),
            volume=int(volume.to_integral_value(rounding=ROUND_HALF_UP)),
            currency=self.currency,
            adjusted=True,
        )
