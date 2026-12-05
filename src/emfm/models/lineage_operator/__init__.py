"""Optional destructive-sampling clone operator; previous models are unchanged."""
from .settings import OperatorSettings
from .statistics import clone_pair_matrices
from .spectral import fit_pair_operator, fit_clone_operator

__all__ = ['OperatorSettings', 'clone_pair_matrices', 'fit_pair_operator', 'fit_clone_operator']
