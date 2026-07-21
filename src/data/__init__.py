"""冻结市场数据的统一读取接口。"""

from .loader import load_series, load_universe
from .schema import OHLCV, MarketDataAdapter, Series, Universe

__all__ = [
    "OHLCV",
    "MarketDataAdapter",
    "Series",
    "Universe",
    "load_series",
    "load_universe",
]
