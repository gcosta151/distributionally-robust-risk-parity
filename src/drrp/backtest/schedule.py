"""Rebalance calendars."""

from __future__ import annotations

import pandas as pd

from drrp.utils.validation import check_datetime_index


def rebalance_dates(
    index: pd.DatetimeIndex,
    start: pd.Timestamp | str,
    end: pd.Timestamp | str | None = None,
    months: tuple[int, ...] = (1, 7),
) -> pd.DatetimeIndex:
    """Return rebalance dates: the first period on or after start, then the first
    period on or after the first calendar day of each rebalance month.

    With weekly data and months=(1, 7), this rebalances in the first week of January
    and July, as in the paper (six-month holding periods).

    Args:
        index: Sorted, unique DatetimeIndex of available periods.
        start: First out-of-sample date; the first rebalance is the first period >= start.
        end: Last out-of-sample date (inclusive); defaults to the last period.
        months: Calendar months (1-12) in which to rebalance.

    Returns:
        Sorted DatetimeIndex of rebalance dates (a subset of index).

    Raises:
        ValueError: If months are invalid or no period falls in [start, end].
    """
    check_datetime_index("index", index)
    if not months or any(m not in range(1, 13) for m in months):
        raise ValueError(f"months must be non-empty values in 1..12, got {months}.")
    start = pd.Timestamp(start)
    end = pd.Timestamp(end) if end is not None else index[-1]
    if end < start:
        raise ValueError(f"end ({end.date()}) is before start ({start.date()}).")

    first_pos = index.searchsorted(start, side="left")
    if first_pos >= len(index) or index[first_pos] > end:
        raise ValueError(f"No period between {start.date()} and {end.date()}.")
    first = index[first_pos]

    dates = [first]
    month_starts = pd.date_range(start=first.to_period("M").to_timestamp(), end=end, freq="MS")
    for boundary in month_starts:
        if boundary.month not in months:
            continue
        pos = index.searchsorted(boundary, side="left")
        if pos < len(index) and index[pos] <= end and index[pos] > first:
            dates.append(index[pos])
    return pd.DatetimeIndex(sorted(set(dates)), name=index.name)
