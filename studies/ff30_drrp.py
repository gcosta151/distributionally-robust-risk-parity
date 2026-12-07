"""Study: DRRP on FF30 value-weighted weekly returns, 2000 to latest.

Nominal RP and simple heuristics as references; DRRP via the dualized min-min program
for all five divergences and three degrees of robustness; the ported SCP-PGA (Julia
defaults) on the paper's three divergences for comparison.

Run with:  python run_study.py studies/ff30_drrp.py
"""

from drrp import DivergenceType
from drrp.runner import BacktestSpec, DataSpec, ModelSpec

DIVERGENCES = list(DivergenceType)  # KL, SKL, JS, H, TV
OMEGAS = [0.15, 0.30, 0.45]

STUDY = {
    "study": None,  # automatic name: ff30vw_weekly_lb104_2000-latest
    "data": DataSpec(n_industries=30, frequency="weekly", weighting="value"),
    "backtest": BacktestSpec(start="2000-01-01", end=None, lookback=104),
    "models": [
        ModelSpec("nominal_rp"),
        ModelSpec("equal_weight"),
        ModelSpec("inverse_vol"),
        *[ModelSpec("dual", divergence=d, omega=w) for d in DIVERGENCES for w in OMEGAS],
        *[
            {"method": "scp_pga", "divergence": d, "omega": w}
            for d in (
                DivergenceType.JENSEN_SHANNON,
                DivergenceType.HELLINGER,
                DivergenceType.TOTAL_VARIATION,
            )
            for w in OMEGAS
        ],
    ],
    "analytics": True,
    "n_jobs": 2,
}
