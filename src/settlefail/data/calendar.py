"""Business-day calendar helpers (reference calendar from the dataset).

Only the list of trading days is used. The calendar's other columns (``vol_spike``,
``volume_multiplier``, ``home_holiday_week``) are generator regime markers and are never used
(decisions.md D-012).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def to_days(values: pd.Series | np.ndarray | list) -> np.ndarray:
    """Convert dates to a ``datetime64[D]`` array."""
    return pd.to_datetime(pd.Series(values)).to_numpy().astype("datetime64[D]")


def business_days_from_calendar(calendar: pd.DataFrame, date_col: str = "trade_date") -> np.ndarray:
    """Sorted unique business days of the reference calendar."""
    return np.unique(to_days(calendar[date_col]))


def extend_business_days(bdays: np.ndarray, settle_days: np.ndarray) -> np.ndarray:
    """Add the settle dates observed after the calendar's last day (the calendar ends on the last
    trade date, but trades near the end settle a few days later)."""
    after = np.unique(settle_days[settle_days > bdays.max()])
    return np.concatenate([bdays, after]) if after.size else bdays


def business_day_lag(
    trade_days: np.ndarray, settle_days: np.ndarray, bdays: np.ndarray
) -> np.ndarray:
    """Business days in (trade_date, settle_date]: 0 = same day, 1 = T+1, ...

    A settle date that is not itself a business day counts as the next business day.
    """
    i_trade = np.searchsorted(bdays, trade_days, side="left")
    i_settle = np.searchsorted(bdays, settle_days, side="left")
    return (i_settle - i_trade).astype(np.int16)


def month_index(days: np.ndarray, first_month: pd.Period) -> np.ndarray:
    """Month number counted from ``first_month`` (= 1)."""
    periods = pd.PeriodIndex(pd.to_datetime(days), freq="M")
    idx = (periods.year - first_month.year) * 12 + (periods.month - first_month.month) + 1
    return np.asarray(idx, dtype=np.int16)


def last_business_days(bdays: np.ndarray, first_month: pd.Period, month: int, k: int) -> np.ndarray:
    """The last ``k`` business days of month number ``month``."""
    in_month = bdays[month_index(bdays, first_month) == month]
    if in_month.size < k:
        raise ValueError(f"Month {month} has only {in_month.size} business days")
    return in_month[-k:]
