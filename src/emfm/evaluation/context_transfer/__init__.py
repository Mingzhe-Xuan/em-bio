"""Paired-reference biological eligibility checks, not deployable predictions."""
from .core import fit_anchor_context, score_profile, target_profiles_by_alignment
from .study import run_context_transfer

__all__=['fit_anchor_context','score_profile','target_profiles_by_alignment','run_context_transfer']
