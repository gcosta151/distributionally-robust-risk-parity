"""Distributionally robust risk parity (DRRP) research codebase.

Reference: G. Costa and R. H. Kwon (2022), "Data-driven distributionally robust risk
parity portfolio optimization", Optimization Methods & Software,
doi:10.1080/10556788.2021.2022143.
"""

from drrp.algorithms.common import Preset
from drrp.ambiguity.divergences import DivergenceType

__all__ = ["DivergenceType", "Preset", "__version__"]

__version__ = "0.1.0"
