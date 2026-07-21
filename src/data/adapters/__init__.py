"""按市场拆分的冻结行情适配器。"""

from .hk import HKMarketDataAdapter
from .us import USMarketDataAdapter

__all__ = ["HKMarketDataAdapter", "USMarketDataAdapter"]
