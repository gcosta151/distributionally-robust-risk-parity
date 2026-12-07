"""SCP-PGA: sequential convex programming with projected gradient ascent (Algorithm 2).

Faithful port of `SCP_PGA_GLL` in the original OptMod2.jl. Each iteration solves the
risk parity problem exactly for the current adversarial distribution p_k, then takes a
projected Barzilai-Borwein gradient step in p with a GLL non-monotone line search.

Behaviour reproduced from the Julia code (see plan.md, Sec. 1.1):
    * no line search at the first iteration; BB step uses |dx' dg|;
    * GLL memory initialized to -inf, so the ascent test is vacuous until full;
    * stopping rule ||p_{k+1} - p_k|| / ||p_k|| < tol, checked from the 2nd iteration;
    * the returned portfolio is RP(Sigma_k), with Sigma_k built from the distribution at
      the start of the last iteration (one iterate behind the final p).

Implementation differences that do not change the iterates: RP subproblems are solved
with CVXPY/Clarabel plus Newton polish instead of Ipopt; projections reuse a compiled
CVXPY problem; Omega = pi pi' is never formed. Safeguards added: omega = 0 returns the
nominal portfolio directly (the original code produced NaN), a zero step in p counts as
convergence, and the line search is capped at max_backtracks.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from drrp.algorithms.common import (
    DRRPRun,
    GLLMemory,
    Preset,
    barzilai_borwein,
    grad_p,
    objective_p_form,
    resolve_preset,
    scenario_moments,
)
from drrp.algorithms.diagnostics import saddle_point_gap
from drrp.ambiguity.divergences import Divergence, DivergenceType, get_divergence
from drrp.ambiguity.sets import AmbiguitySet
from drrp.core.risk import risk_contribution_cv
from drrp.optimizers.base import AllocationProblem, OptimizationError, Optimizer
from drrp.optimizers.risk_parity import NominalRiskParity

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SCPPGASettings:
    """Tuning parameters of SCP-PGA.

    Args:
        gamma0: Initial ascent step size (first iteration).
        beta: GLL sufficient-increase constant.
        memory: GLL memory length m.
        tau: Line-search shrink factor.
        tol: Tolerance on ||p_{k+1} - p_k|| / ||p_k||.
        max_iter: Maximum number of iterations.
        max_backtracks: Safeguard on line-search reductions per iteration.
    """

    gamma0: float = 0.01
    beta: float = 1e-3
    memory: int = 10
    tau: float = 0.9
    tol: float = 5e-4
    max_iter: int = 250
    max_backtracks: int = 500

    @classmethod
    def julia(cls) -> SCPPGASettings:
        """Defaults of the original Julia code (OptMod2.jl)."""
        return cls()

    @classmethod
    def paper(cls) -> SCPPGASettings:
        """Parameters stated in Sec. 4.1 of the paper."""
        return cls(gamma0=0.1, beta=1e-6, memory=10, tau=0.9, tol=1e-4, max_iter=250)

    @classmethod
    def from_preset(cls, preset: Preset | str) -> SCPPGASettings:
        """Return settings for Preset.JULIA ("julia") or Preset.PAPER ("paper")."""
        presets = {Preset.JULIA: cls.julia, Preset.PAPER: cls.paper}
        return presets[resolve_preset(preset)]()


class SCPPGA(Optimizer):
    """Distributionally robust risk parity via SCP-PGA (Algorithm 2).

    Args:
        divergence: A DivergenceType (e.g. DivergenceType.HELLINGER) or its string value
            ("KL", "SKL", "JS", "H", "TV").
        omega: Degree of robustness in [0, 1].
        preset: Preset.JULIA ("julia", original code defaults) or Preset.PAPER ("paper",
            Sec. 4.1); ignored if settings is given.
        settings: Explicit SCPPGASettings.
        kappa: Log-barrier weight (1 in the original code).
        compute_gap: If True, report the saddle-point gap of the final iterate (one
            extra conic solve per rebalance).
        name: Display name; defaults to "SCPPGA_<div>_<omega>".
    """

    algorithm = "SCP-PGA"

    def __init__(
        self,
        divergence: DivergenceType | str | Divergence = DivergenceType.JENSEN_SHANNON,
        omega: float = 0.3,
        preset: Preset | str = Preset.JULIA,
        settings: SCPPGASettings | None = None,
        kappa: float = 1.0,
        compute_gap: bool = False,
        name: str | None = None,
    ) -> None:
        div = get_divergence(divergence)
        if not 0.0 <= omega <= 1.0:
            raise ValueError(f"omega must lie in [0, 1], got {omega}.")
        self.divergence = div
        self.omega = float(omega)
        self.settings = settings if settings is not None else SCPPGASettings.from_preset(preset)
        self.preset = resolve_preset(preset).value if settings is None else "custom"
        self.kappa = float(kappa)
        self.compute_gap = bool(compute_gap)
        self.rp = NominalRiskParity(kappa=self.kappa)
        self._sets: dict[int, AmbiguitySet] = {}
        super().__init__(name or f"SCPPGA_{div.key}_{self.omega:.2f}")
        self.params = {
            "algorithm": self.algorithm,
            "divergence": div.key,
            "omega": self.omega,
            "preset": self.preset,
            "kappa": self.kappa,
            **asdict(self.settings),
        }

    def ambiguity_set(self, n_scenarios: int) -> AmbiguitySet:
        """Return (and cache) the ambiguity set for T scenarios."""
        if n_scenarios not in self._sets:
            self._sets[n_scenarios] = AmbiguitySet(self.divergence, self.omega, n_scenarios)
        return self._sets[n_scenarios]

    def _rp(self, sigma: np.ndarray, assets: pd.Index):
        return self.rp.solve_covariance(pd.DataFrame(sigma, index=assets, columns=assets))

    def run(self, returns: pd.DataFrame) -> DRRPRun:
        """Run SCP-PGA on a scenario matrix.

        Args:
            returns: Scenario matrix (T x n), rows = scenarios, columns = assets.

        Returns:
            DRRPRun with the DRRP portfolio, adversarial distribution and history.

        Raises:
            OptimizationError: If a subproblem fails or the line search breaks down.
        """
        cfg = self.settings
        assets = returns.columns
        R = returns.to_numpy(dtype=float)
        T = R.shape[0]
        amb = self.ambiguity_set(T)
        q = amb.nominal
        fallbacks_start = amb.fallback_count
        t_start = time.perf_counter()

        p_k = q.copy()
        _, sigma_nom = scenario_moments(R, q)
        if amb.radius == 0.0:
            rp = self._rp(sigma_nom, assets)
            sig = pd.DataFrame(sigma_nom, index=assets, columns=assets)
            return DRRPRun(
                rp.weights,
                rp.proxy,
                q,
                sig,
                sig,
                rp.weights,
                0,
                True,
                pd.DataFrame(),
                {"radius": 0.0, "divergence_value": 0.0},
            )

        gamma = cfg.gamma0
        memory = GLLMemory(cfg.memory)
        p_old = None
        g = None
        x_nom = None
        sigma_k = None
        rel_change = np.nan
        converged = False
        rows: list[dict[str, Any]] = []
        k = 0
        for k in range(1, cfg.max_iter + 1):
            _, sigma_k = scenario_moments(R, p_k)
            rp = self._rp(sigma_k, assets)
            y_k = rp.proxy.to_numpy()
            if k == 1:
                x_nom = rp.weights
            pi_k = R @ y_k
            f_k = objective_p_form(p_k, y_k, pi_k, self.kappa)

            if k == 1:
                g = grad_p(pi_k, p_k)
            else:
                g_old = g
                g = grad_p(pi_k, p_k)
                dx = p_k - p_old
                if not np.any(dx):
                    converged, rel_change = True, 0.0
                    break
                gamma = barzilai_borwein(dx, g - g_old)

            memory.push(f_k)
            p_old = p_k
            h_k = amb.project(p_k + gamma * g) - p_k

            eta = 1.0
            p_temp = p_k + eta * h_k
            backtracks = 0
            if k > 1:
                slope = float(h_k @ g)
                while (
                    objective_p_form(p_temp, y_k, pi_k, self.kappa) - memory.min()
                    < cfg.beta * eta * slope
                ):
                    eta *= cfg.tau
                    p_temp = p_k + eta * h_k
                    backtracks += 1
                    if backtracks > cfg.max_backtracks:
                        raise OptimizationError(
                            f"{self.name}: line search failed at iteration {k}."
                        )
            p_k = p_temp

            if k > 1:
                rel_change = float(np.linalg.norm(p_k - p_old) / np.linalg.norm(p_old))
            rows.append(
                {
                    "iteration": k,
                    "objective": f_k,
                    "gamma": gamma,
                    "eta": eta,
                    "backtracks": backtracks,
                    "rel_change": rel_change,
                }
            )
            if k > 1 and rel_change < cfg.tol:
                converged = True
                break
        else:
            logger.warning("%s ran out of iterations (%d).", self.name, cfg.max_iter)

        final = self._rp(sigma_k, assets)
        sigma_df = pd.DataFrame(sigma_k, index=assets, columns=assets)
        info = {
            "radius": amb.radius,
            "divergence_value": amb.distance(p_k),
            "projection_fallbacks": amb.fallback_count - fallbacks_start,
            "worst_case_variance": float(final.weights @ sigma_k @ final.weights),
            "nominal_variance": float(x_nom @ sigma_nom @ x_nom),
            "runtime": time.perf_counter() - t_start,
        }
        return DRRPRun(
            weights=final.weights,
            proxy=final.proxy,
            p=p_k,
            sigma=sigma_df,
            sigma_nominal=pd.DataFrame(sigma_nom, index=assets, columns=assets),
            weights_nominal=x_nom,
            iterations=k,
            converged=converged,
            history=pd.DataFrame(rows),
            info=info,
        )

    def _solve(self, problem: AllocationProblem) -> tuple[pd.Series, dict[str, Any]]:
        result = self.run(problem.returns)
        info = {
            "status": "optimal" if result.converged else "max_iter",
            "iterations": result.iterations,
            "converged": result.converged,
            **result.info,
            "erc_cv_worst_case": risk_contribution_cv(result.weights, result.sigma),
            "p": result.p,
            "history": result.history,
        }
        if self.compute_gap:
            gap = saddle_point_gap(
                problem.returns, self.ambiguity_set(problem.n_scenarios), result.p, self.kappa
            )
            info.update(saddle_gap=gap["gap"], saddle_gap_rel=gap["relative_gap"])
        return result.weights, info
