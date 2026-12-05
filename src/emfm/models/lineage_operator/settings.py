from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class OperatorSettings:
    self_pair_correction: bool = True
    clone_selection: str = 'all_observed_union'
    capture_model: str = 'arbitrary_time_scalar'
    state_model: str = 'known_two_state'
    rank_tolerance: float = 1e-10
    condition_limit: float = 1e8
    numerical_tolerance: float = 1e-9

    def validate(self):
        if type(self.self_pair_correction) is not bool:
            raise ValueError('self_pair_correction must be boolean')
        if self.clone_selection not in ('all_observed_union', 'observed_at_both_times'):
            raise ValueError('Unknown clone_selection')
        if self.capture_model not in ('arbitrary_time_scalar', 'fixed_type_bias_times_time_scalar'):
            raise NotImplementedError('Only time scalar or fixed type capture bias is supported')
        if self.state_model != 'known_two_state':
            raise NotImplementedError('General states, latent emissions and matrix-log branches are not implemented')
        for name in ('rank_tolerance', 'condition_limit', 'numerical_tolerance'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(name+' must be finite and positive')
        if self.rank_tolerance >= 1 or self.condition_limit <= 1:
            raise ValueError('Require rank_tolerance < 1 and condition_limit > 1')
        return self

    def to_dict(self):
        return asdict(self)
