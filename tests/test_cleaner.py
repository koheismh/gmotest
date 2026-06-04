"""data.cleaner のテスト。"""

from __future__ import annotations

import pandas as pd

from mltrading.core.types import OHLCV_INDEX_NAME, Timeframe
from mltrading.data.cleaner import clean_ohlcv


def _df(index, rows: dict) -> pd.DataFrame:
    idx = pd.DatetimeIndex(index, tz="UTC", name=OHLCV_INDEX_NAME)
    return pd.DataFrame(rows, index=idx)


def test_clean_valid_data_unchanged() -> None:
    idx = pd.date_range("2024-01-01", periods=4, freq="1min", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [100, 101, 102, 103],
            "high": [101, 102, 103, 104],
            "low": [99, 100, 101, 102],
            "close": [100.5, 101.5, 102.5, 103.5],
            "volume": [1, 1, 1, 1],
        },
        index=idx,
    )
    clean, summary = clean_ohlcv(df, timeframe=Timeframe("1min"))
    assert summary.rows_out == 4
    assert summary.missing_bars == 0
    assert summary.negative_price == 0


def test_detects_and_drops_invalid_rows() -> None:
    idx = pd.date_range("2024-01-01", periods=3, freq="1min", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [100, 101, 102],
            "high": [101, 100, 103],   # 2行目 high<low
            "low": [99, 102, 101],
            "close": [100.5, 101.5, 102.5],
            "volume": [1, 1, 1],
        },
        index=idx,
    )
    clean, summary = clean_ohlcv(df, timeframe=Timeframe("1min"))
    assert summary.high_low_inverted == 1
    assert summary.rows_out == 2


def test_detects_negative_price() -> None:
    idx = pd.date_range("2024-01-01", periods=2, freq="1min", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [100, -5],
            "high": [101, 0],
            "low": [99, -10],
            "close": [100.5, -7],
            "volume": [1, 1],
        },
        index=idx,
    )
    clean, summary = clean_ohlcv(df, timeframe=Timeframe("1min"))
    assert summary.negative_price == 1
    assert summary.rows_out == 1


def test_missing_bars_detected_drop_policy() -> None:
    # 00:00, 00:01, (00:02欠), 00:03
    idx = pd.to_datetime(
        ["2024-01-01 00:00", "2024-01-01 00:01", "2024-01-01 00:03"], utc=True
    )
    df = pd.DataFrame(
        {
            "open": [100, 101, 103],
            "high": [101, 102, 104],
            "low": [99, 100, 102],
            "close": [100.5, 101.5, 103.5],
            "volume": [1, 1, 1],
        },
        index=idx,
    )
    clean, summary = clean_ohlcv(df, timeframe=Timeframe("1min"), missing_policy="drop")
    assert summary.expected_bars == 4
    assert summary.missing_bars == 1
    assert summary.rows_out == 3  # drop では穴は埋めない


def test_missing_bars_filled_fill_policy() -> None:
    idx = pd.to_datetime(
        ["2024-01-01 00:00", "2024-01-01 00:01", "2024-01-01 00:03"], utc=True
    )
    df = pd.DataFrame(
        {
            "open": [100, 101, 103],
            "high": [101, 102, 104],
            "low": [99, 100, 102],
            "close": [100.5, 101.5, 103.5],
            "volume": [1, 1, 1],
        },
        index=idx,
    )
    clean, summary = clean_ohlcv(df, timeframe=Timeframe("1min"), missing_policy="fill")
    assert summary.missing_bars == 1
    assert summary.rows_out == 4  # 穴を補完
    # 補完された足は volume=0、価格は前方補完
    filled = clean.loc["2024-01-01 00:02"]
    assert filled["volume"] == 0.0
    assert filled["close"] == 101.5


def test_duplicated_index_removed() -> None:
    idx = pd.to_datetime(
        ["2024-01-01 00:00", "2024-01-01 00:00", "2024-01-01 00:01"], utc=True
    )
    df = pd.DataFrame(
        {
            "open": [100, 100, 101],
            "high": [101, 101, 102],
            "low": [99, 99, 100],
            "close": [100.5, 100.5, 101.5],
            "volume": [1, 1, 1],
        },
        index=idx,
    )
    clean, summary = clean_ohlcv(df, timeframe=Timeframe("1min"))
    assert summary.duplicated_index == 1
    assert summary.rows_out == 2
