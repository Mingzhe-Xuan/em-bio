"""Optional deconvolution from within-gene tag evidence."""
from .fit import fit_age_mixture
from .likelihood import likelihood,information,validate_inputs

__all__=['fit_age_mixture','likelihood','information','validate_inputs']
