"""Optional coupled-reference deconvolution; existing models stay unchanged."""
from .model import ContextMixture, relative_alignment
from .fit import fit_context_mixture, fit_flat_reference

__all__=['ContextMixture','relative_alignment','fit_context_mixture','fit_flat_reference']
