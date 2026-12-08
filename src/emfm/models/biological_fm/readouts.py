"""Original train-selected native kernel controls with no query-label input."""
from emfm.data.biological_fm.cache import validate_task
from emfm.models.native_view_readout import fit_native_views
from .encoding import validated_views


def fit_frozen(views,task,model,alphas,bandwidths):
    validate_task(task)
    x=validated_views(views,model,len(task['sample_ids']))
    return fit_native_views(x,task['labels'],task['groups'],
        [(task['inner_training'],task['inner_validation'])],task['final_training'],task['evaluation'],alphas,bandwidths)
