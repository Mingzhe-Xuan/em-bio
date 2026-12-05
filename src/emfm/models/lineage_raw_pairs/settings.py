from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class RawPairSettings:
    observation_design: str = 'serial_destructive_uniform_harvest'
    dynamics_model: str = 'constant_linear_two_state'
    gram_feasibility: str = 'symmetric_nonnegative_relaxation'
    gram_model: str = 'joint'
    gram_weighting: str = 'upper_once'
    capture_model: str = 'free_time_type_exposure'
    rank_policy: str = 'strict_empirical'
    starts: tuple = ((0., .3, .3), (.5, .3, .6), (-.5, .6, .3))
    initial_gram: str = 'observed_smoothed'
    initial_pair_smoothing: float = .5
    max_iterations: int = 200
    m_step_iterations: int = 30
    direct_iterations: int = 500
    maximum_contrast: float = 3.
    minimum_switch: float = 1e-6
    maximum_switch: float = 3.
    minimum_pair_mean: float = 1e-10
    maximum_pair_mean: float = 100.
    maximum_log_exposure: float = 12.
    objective_tolerance: float = 1e-9
    score_tolerance: float = 1e-5
    monotonic_tolerance: float = 1e-12
    boundary_tolerance: float = 1e-5
    rank_tolerance: float = 1e-10
    ambiguity_objective_tolerance: float = 1e-7
    ambiguity_gap_tolerance: float = .02

    def validate(self):
        for name,value in [('observation_design','serial_destructive_uniform_harvest'),
                           ('dynamics_model','constant_linear_two_state'),
                           ('gram_feasibility','symmetric_nonnegative_relaxation')]:
            if getattr(self,name)!=value: raise NotImplementedError('Unsupported '+name+' assumption')
        if self.gram_model not in ('joint', 'fixed_empirical') or self.gram_weighting not in ('upper_once', 'ordered'):
            raise ValueError('Unknown Gram model or weighting')
        if self.capture_model != 'free_time_type_exposure':
            raise NotImplementedError('Only free time/type exposure is implemented')
        if self.rank_policy not in ('strict_empirical', 'fit_diagnostic_only') or self.initial_gram not in ('observed_smoothed', 'uniform_mass'):
            raise ValueError('Unknown rank policy or Gram initialization')
        for name in ('max_iterations', 'm_step_iterations', 'direct_iterations'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(name+' must be a positive integer')
        for name in ('initial_pair_smoothing','maximum_contrast','minimum_switch','maximum_switch',
                     'minimum_pair_mean','maximum_pair_mean','maximum_log_exposure','objective_tolerance',
                     'score_tolerance','monotonic_tolerance','boundary_tolerance','rank_tolerance',
                     'ambiguity_objective_tolerance','ambiguity_gap_tolerance'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError('Positive finite '+name+' required')
        if self.minimum_switch >= self.maximum_switch or self.minimum_pair_mean >= self.maximum_pair_mean:
            raise ValueError('Ordered positive search bounds required')
        if not self.starts: raise ValueError('Fixed starts required')
        for contrast, b, c in self.starts:
            if not -self.maximum_contrast < contrast < self.maximum_contrast or not self.minimum_switch < b < self.maximum_switch or not self.minimum_switch < c < self.maximum_switch:
                raise ValueError('Starts must lie strictly inside generator bounds')
        return self

    def to_dict(self): return asdict(self)
