# Distributionally robust risk parity (DRRP)

Python code for distributionally robust risk parity portfolios, accompanying

> G. Costa and R. H. Kwon (2022). Data-driven distributionally robust risk parity portfolio
> optimization. *Optimization Methods and Software*, 37(5), 1876–1911.
> [doi:10.1080/10556788.2021.2022143](https://doi.org/10.1080/10556788.2021.2022143)

**Website:** <https://gcosta151.github.io/distributionally-robust-risk-parity/>, with the
min–min reformulation, a getting-started guide and the numerical experiments.

The package `drrp` provides:

- **An exact min–min reformulation** of the DRRP minimax problem, solved as a single conic
  program (Clarabel via CVXPY) for five statistical distances: Kullback–Leibler, symmetric
  KL, Jensen–Shannon, Hellinger and total variation.
- **Python ports of the original algorithms** of the paper (SCP–PGA and PGDA).
- **A walk-forward backtester** that runs any allocation method, with standard analytics,
  comparison tables and figures, and cached, declarative studies.

## Installation

Python 3.12 or later.

```bash
git clone https://github.com/gcosta151/distributionally-robust-risk-parity.git
cd distributionally-robust-risk-parity
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"          # the package plus pytest and ruff; use -e . for the package only
pytest -m "not data"             # unit tests; the data tests run once the data cache exists
```

## Quick start

```python
from drrp import DivergenceType
from drrp.algorithms.dual import DualDRRP
from drrp.data.loader import load_industry_returns
from drrp.optimizers.base import AllocationProblem

data = load_industry_returns(30, "weekly", "value")      # Ken French data, cached under data/
excess = data.returns.sub(data.risk_free, axis=0)
window = excess.iloc[-104:]                                # last two years of weekly returns

model = DualDRRP(divergence=DivergenceType.HELLINGER, omega=0.3)
solution = model.solve(AllocationProblem(window))
solution.weights                                           # long-only weights summing to one
```

See the [getting-started guide](https://gcosta151.github.io/distributionally-robust-risk-parity/getting-started.html)
for backtests, studies and adding your own allocation method.

## Reproducing the numerical experiments

```bash
python run_study.py studies/ff30_drrp.py                       # FF30 backtests (cached under results/)
python experiments/e2_site_benchmarks.py accuracy --budget 600
python experiments/e2_site_benchmarks.py scale --budget 600
python experiments/e2_site_benchmarks.py report               # tables and figures for the website
```

The industry portfolio returns and the risk-free rate are downloaded from the
[Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
on first use and cached locally (set `DRRP_DATA_DIR` to change the location). The data are
not redistributed with this repository.

## Repository layout

```
src/drrp/
  algorithms/   min-min conic program (dual.py), SCP-PGA and PGDA ports, saddle-point gap
  ambiguity/    statistical distances (DivergenceType) and ambiguity sets
  optimizers/   Optimizer interface, nominal risk parity (log-barrier), heuristics
  backtest/     rebalance schedule, walk-forward engine, analytics
  core/         weighted moments, risk contributions
  data/         Ken French download, cache, weekly compounding, synthetic data
  comparison.py tables and figures across models
  runner.py     declarative studies with cached results
run_study.py    command-line entry point for studies
studies/        study definitions
experiments/    scripts behind the website's numerical experiments
site/           the website (Quarto)
tests/          test suite
```

## Citation

If you use this code, please cite the paper above (see also `CITATION.cff`).

## License

MIT; see [LICENSE](LICENSE).
