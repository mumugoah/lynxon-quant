"""统一市场数据模型。

数据层不向研究代码泄露交易所的原始字段名。无论数据来自港股还是美股，
研究端拿到的都是 :class:`OHLCV` 组成的不可变 :class:`Series`。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from math import isfinite


@dataclass(frozen=True, slots=True)
class OHLCV:
    """一根已复权的日线行情。``volume`` 的单位始终是股数。"""

    ticker: str
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: int
    currency: str
    adjusted: bool = True

    def __post_init__(self) -> None:
        if not self.ticker:
            raise ValueError("ticker 不能为空")
        if self.currency not in {"HKD", "USD"}:
            raise ValueError(f"不支持的币种：{self.currency}")
        prices = (self.open, self.high, self.low, self.close)
        if not all(isfinite(value) and value > 0 for value in prices):
            raise ValueError("OHLC 价格必须是有限正数")
        if self.high < max(self.open, self.close) or self.low > min(self.open, self.close):
            raise ValueError("OHLC 价格范围不一致")
        if self.volume < 0:
            raise ValueError("volume 不能为负")


@dataclass(frozen=True, slots=True)
class Series:
    """单一标的、单一币种的同构 OHLCV 日线序列。"""

    ticker: str
    market: str
    currency: str
    adjusted: bool
    ohlcv: tuple[OHLCV, ...]

    def __post_init__(self) -> None:
        if self.market not in {"HK", "US"}:
            raise ValueError(f"不支持的市场：{self.market}")
        if not self.ohlcv:
            raise ValueError("Series 至少需要一根行情")
        if tuple(sorted(bar.date for bar in self.ohlcv)) != tuple(bar.date for bar in self.ohlcv):
            raise ValueError("OHLCV 必须按日期升序排列")
        for bar in self.ohlcv:
            if (bar.ticker, bar.currency, bar.adjusted) != (
                self.ticker,
                self.currency,
                self.adjusted,
            ):
                raise ValueError("Series 元数据必须与每根 OHLCV 一致")

    @property
    def dates(self) -> tuple[date, ...]:
        return tuple(bar.date for bar in self.ohlcv)

    @property
    def closes(self) -> tuple[float, ...]:
        return tuple(bar.close for bar in self.ohlcv)


@dataclass(frozen=True, slots=True)
class Universe:
    """一次加载得到的冻结标的集合。"""

    name: str
    series: tuple[Series, ...]

    def __post_init__(self) -> None:
        tickers = self.tickers
        if len(tickers) != len(set(tickers)):
            raise ValueError("Universe 中 ticker 不能重复")

    @property
    def tickers(self) -> tuple[str, ...]:
        return tuple(item.ticker for item in self.series)


class MarketDataAdapter(ABC):
    """把某个交易所的原始冻结行映射成统一 OHLCV。"""

    market: str
    currency: str

    @abstractmethod
    def adapt(self, ticker: str, row: Mapping[str, str], *, lot_size: int = 1) -> OHLCV:
        """将一行原始行情转换为统一字段。"""

    def build_series(
        self,
        ticker: str,
        rows: Sequence[Mapping[str, str]],
        *,
        lot_size: int = 1,
    ) -> Series:
        bars = tuple(self.adapt(ticker, row, lot_size=lot_size) for row in rows)
        return Series(
            ticker=ticker,
            market=self.market,
            currency=self.currency,
            adjusted=True,
            ohlcv=bars,
        )
