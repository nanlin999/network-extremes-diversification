"""tailsync: tail diversification, potential relief and synchronization of exposure under network aggregation.

Main entry points
    tail_diversification(S, W, season, pop)       population kappa-bar, potential relief, rho-bar and intervals
    synchronization_curve(S, season, xy_km, ...)  rho-bar(x; d) and the extremogram chi-bar(x; d)
    return_levels, bootstrap_levels                GPD return levels and their season-block bootstrap
    routine_from_shares, routine_from_commuting, routine_at_distance   ways to build W
"""
from .levels import BootLevels, bootstrap_levels, gpd_fit, gpd_quantile, return_levels
from .core import TailResult, check_routine, default_shifts, small_sample_factor, synchronization_curve, \
    tail_diversification
from .routines import lonlat_to_km, routine_at_distance, routine_from_commuting, routine_from_shares

__all__ = ["BootLevels", "bootstrap_levels", "gpd_fit", "gpd_quantile", "return_levels", "TailResult",
           "check_routine", "default_shifts", "small_sample_factor", "synchronization_curve",
           "tail_diversification", "lonlat_to_km", "routine_at_distance", "routine_from_commuting",
           "routine_from_shares"]
__version__ = "1.0.0"
