"""Drop-in GPGA-AutoM extensions: arbitrary-M fitting, 1-SE LODO-CV, BMA, and gene-level bootstrap CI."""

from .core import (
    fit_panel_auto_M,
    fit_panel_with_M,
    fit_reference_stage,
    fit_single_query,
    gpga_bootstrap_ci,
    load_base_protocol,
    select_M_lodo_cv,
)

__all__ = [
    "fit_panel_auto_M",
    "fit_panel_with_M",
    "fit_reference_stage",
    "fit_single_query",
    "gpga_bootstrap_ci",
    "load_base_protocol",
    "select_M_lodo_cv",
]
