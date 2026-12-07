"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

ASSET_NAMES = ["A", "B", "C", "D", "E"]


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture
def scenarios(rng: np.random.Generator) -> pd.DataFrame:
    """104 weekly-like return scenarios for 5 correlated assets."""
    n = len(ASSET_NAMES)
    loadings = rng.uniform(0.5, 1.5, n)
    market = rng.standard_normal(104) * 0.02
    idio = rng.standard_normal((104, n)) * rng.uniform(0.005, 0.03, n)
    data = market[:, None] * loadings + idio
    index = pd.date_range("2000-01-07", periods=104, freq="W-FRI", name="date")
    return pd.DataFrame(data, index=index, columns=ASSET_NAMES)


@pytest.fixture
def weekly_panel(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.Series]:
    """Ten years of synthetic weekly total returns and a constant risk-free rate."""
    n = len(ASSET_NAMES)
    index = pd.date_range("1996-01-05", "2005-12-30", freq="W-FRI", name="date")
    market = rng.standard_normal(len(index)) * 0.02
    data = (
        0.001
        + market[:, None] * rng.uniform(0.6, 1.4, n)
        + rng.standard_normal((len(index), n)) * 0.01
    )
    returns = pd.DataFrame(data, index=index, columns=ASSET_NAMES)
    risk_free = pd.Series(0.0005, index=index, name="RF")
    return returns, risk_free
