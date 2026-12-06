"""Independent biologically coupled response hypothesis for deconvolution."""
from .model import ProgramReference, PreparedProgramMixture, information_diagnostic
from .fit import ProgramFitSettings, fit_program_mixture

__all__ = ['ProgramReference', 'PreparedProgramMixture', 'information_diagnostic', 'ProgramFitSettings', 'fit_program_mixture']
