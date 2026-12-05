"""Explicit research assumptions; planned alternatives never silently fall back."""
from dataclasses import asdict, dataclass


ASSUMPTION_OPTIONS = {
    "observation_model": {"finite_cells": True, "mean_only": True},
    "cell_count_prior": {"multinomial": True, "unrestricted": True},
    "pool_occupancy": {"known": True, "uncertain": False},
    "reference_model": {"fixed": True, "state_variable": False},
    "rna_yield_variation": {"shared": True, "cell_specific": True, "cell_specific_unknown": False},
    "read_sampling": {"multinomial": True, "overdispersed": False},
    "pool_dependence": {"independent": True, "correlated": False},
    "population_model": {"shared": True, "donor_specific": False},
    "library_depth_model": {"conditioned_design": True, "rna_dependent": False},
    "pool_inclusion": {"unselected": True, "yield_selected": False},
}


@dataclass(frozen=True)
class CellPoolSettings:
    observation_model: str = "finite_cells"
    cell_count_prior: str = "multinomial"
    learn_rna_yields: bool = True
    pool_occupancy: str = "known"
    reference_model: str = "fixed"
    rna_yield_variation: str = "shared"
    read_sampling: str = "multinomial"
    pool_dependence: str = "independent"
    population_model: str = "shared"
    library_depth_model: str = "conditioned_design"
    pool_inclusion: str = "unselected"

    def validate(self):
        if not isinstance(self.learn_rna_yields, bool):
            raise ValueError("learn_rna_yields must be boolean")
        for name, alternatives in ASSUMPTION_OPTIONS.items():
            selected = getattr(self, name)
            if selected not in alternatives:
                raise ValueError(f"Unknown {name} setting: {selected}")
            if not alternatives[selected]:
                raise NotImplementedError(f"Hypothesis {name}={selected} is registered but not implemented")
        if self.observation_model == "mean_only":
            if self.learn_rna_yields:
                raise ValueError("Mean-only joint cell fraction/yield estimation is unidentifiable; fix yields")
            if self.cell_count_prior != "multinomial":
                raise ValueError("Mean-only control has no latent cell-count distribution")
        return self

    def to_dict(self):
        return asdict(self)
