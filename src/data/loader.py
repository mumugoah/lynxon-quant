"""只读本仓库 ``data/frozen`` 的可复现行情加载器。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from data.adapters import HKMarketDataAdapter, USMarketDataAdapter
from data.schema import Series, Universe

FROZEN_ROOT = Path(__file__).resolve().parents[2] / "data" / "frozen"
MANIFEST = FROZEN_ROOT / "universe.json"
_ADAPTERS = {"HK": HKMarketDataAdapter(), "US": USMarketDataAdapter()}


def _manifest() -> dict[str, Any]:
    with MANIFEST.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("version") != 1:
        raise ValueError("不支持的冻结数据版本")
    return manifest


def _instrument(ticker: str) -> dict[str, Any]:
    for item in _manifest()["instruments"]:
        if item["ticker"] == ticker:
            return item
    raise KeyError(f"冻结数据集不存在 ticker：{ticker}")


def load_series(ticker: str) -> Series:
    """从仓库内的冻结源加载一只标的；绝不联网。"""

    instrument = _instrument(ticker.upper())
    adapter = _ADAPTERS[instrument["market"]]
    path = FROZEN_ROOT / instrument["file"]
    with path.open(newline="", encoding="utf-8") as handle:
        rows = tuple(csv.DictReader(handle))
    return adapter.build_series(ticker.upper(), rows, lot_size=int(instrument.get("lot_size", 1)))


def load_universe() -> Universe:
    """加载完整冻结宇宙；每次均从相同仓库文件重建相等的值对象。"""

    manifest = _manifest()
    return Universe(
        name=manifest["name"],
        series=tuple(load_series(item["ticker"]) for item in manifest["instruments"]),
    )
