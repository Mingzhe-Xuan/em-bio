from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class LineageMomentSettings:
    capture_model: str = 'common_unknown'
    rate_model: str = 'single_type_constant'
    observation_design: str = 'destructive_known_fractions'
    clone_inclusion: str = 'all_observed_positive'
    cell_dynamics: str = 'linear_independent'
    state_assignment: str = 'known'

    def validate(self):
        choices = {
            'capture_model': {'common_unknown': True, 'known_relative': True, 'arbitrary_unknown': False},
            'rate_model': {'single_type_constant': True, 'two_type_symmetric_constant': True, 'general_multitype': False},
            'observation_design': {'destructive_known_fractions': True, 'unknown_fractions': False},
            'clone_inclusion': {'all_observed_positive': True, 'shared_across_times': False, 'large_clones_only': False},
            'cell_dynamics': {'linear_independent': True, 'heterogeneous_clone_rates': False},
            'state_assignment': {'known': True, 'latent_measurement': False},
        }
        for name, options in choices.items():
            value = getattr(self, name)
            if value not in options:
                raise ValueError('Unknown '+name+' setting: '+str(value))
            if not options[value]:
                raise NotImplementedError('Hypothesis '+name+'='+value+' is not implemented')
        return self

    def to_dict(self):
        return asdict(self)
