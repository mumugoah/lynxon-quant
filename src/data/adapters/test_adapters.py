"""港美适配器与冻结加载器的契约测试。"""

from __future__ import annotations

from datetime import date

import pytest

from data import load_series, load_universe
from data.adapters.hk import HKMarketDataAdapter
from data.adapters.us import USMarketDataAdapter
from metrics import returns


def test_hk_adapter_maps_fields_and_converts_lots_to_shares() -> None:
    bar = HKMarketDataAdapter().adapt(
        "0700.HK",
        {
            "trade_date": "2024-01-02",
            "open_price": "280.5",
            "high_price": "285.0",
            "low_price": "279.0",
            "close_adjusted": "283.0",
            "volume_lots": "123.5",
        },
        lot_size=100,
    )
    assert bar.date == date(2024, 1, 2)
    assert (bar.open, bar.high, bar.low, bar.close) == (280.5, 285.0, 279.0, 283.0)
    assert bar.volume == 12_350
    assert bar.currency == "HKD"
    assert bar.adjusted is True


def test_us_adapter_maps_fields_and_marks_usd() -> None:
    bar = USMarketDataAdapter().adapt(
        "MSFT",
        {
            "Date": "2024-01-02",
            "Open": "370.0",
            "High": "375.0",
            "Low": "369.0",
            "Adjusted Close": "374.0",
            "Volume": "12345678",
        },
    )
    assert bar.date == date(2024, 1, 2)
    assert (bar.open, bar.high, bar.low, bar.close) == (370.0, 375.0, 369.0, 374.0)
    assert bar.volume == 12_345_678
    assert bar.currency == "USD"
    assert bar.adjusted is True


def test_load_series_is_homogeneous_for_hk_and_us() -> None:
    hk = load_series("0700.HK")
    us = load_series("MSFT")
    assert hk.market == "HK" and hk.currency == "HKD"
    assert us.market == "US" and us.currency == "USD"
    for series in (hk, us):
        assert series.adjusted is True
        assert series.ohlcv
        assert all(bar.adjusted is True for bar in series.ohlcv)
        assert all(isinstance(bar.volume, int) for bar in series.ohlcv)
        assert all(bar.currency == series.currency for bar in series.ohlcv)


def test_frozen_universe_is_reproducible() -> None:
    first = load_universe()
    second = load_universe()
    assert first == second
    assert first.tickers == second.tickers
    assert 20 <= len(first.series) <= 40


def test_msft_adjusted_ex_dividend_return_has_no_false_crash() -> None:
    series = load_series("MSFT")
    index = series.dates.index(date(2023, 8, 16))  # Microsoft 2023-08-16 除息日
    daily_return = returns(series.closes)[index - 1]
    assert abs(float(daily_return)) <= 0.05


def test_missing_ticker_is_explicit() -> None:
    with pytest.raises(KeyError, match="不存在"):
        load_series("MISSING")
