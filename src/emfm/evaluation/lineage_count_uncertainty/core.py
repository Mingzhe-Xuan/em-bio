"""Paired global-barcode resampling for fixed predictive count distributions."""
import numpy as np


def paired_delta(first,second):
    ids=np.asarray(first['clone_columns']);other=np.asarray(second['clone_columns'])
    y=np.asarray(first['late']);other_y=np.asarray(second['late'])
    a,b=np.asarray(first['log_probability']),np.asarray(second['log_probability'])
    if ids.ndim!=1 or not len(ids) or any(v.shape!=ids.shape for v in (other,y,other_y,a,b)):
        raise ValueError('Nonempty aligned held-out paired predictions required')
    if not np.array_equal(ids,other) or not np.array_equal(y,other_y):raise ValueError('Exact barcode order and observed outcome agreement required')
    if any(not np.isfinite(v).all() for v in (ids,y,a,b)) or np.any(ids<0) or np.any(ids!=np.floor(ids)) or len(np.unique(ids))!=len(ids) or np.any(y<0) or np.any(y!=np.floor(y)) or np.any(a>1e-10) or np.any(b>1e-10):
        raise ValueError('Unique integer barcodes, observed counts and valid finite log probabilities required')
    return ids.astype(np.int64),b-a


def cluster_counts(cluster_ids,replicates,seed):
    ids=np.asarray(cluster_ids)
    if ids.ndim!=1 or not len(ids) or len(ids)!=len(np.unique(ids)) or type(replicates) is not int or replicates<1 or type(seed) is not int or seed<0:
        raise ValueError('Unique global clusters, positive replicates and fixed seed required')
    return np.random.default_rng(seed).multinomial(len(ids),np.ones(len(ids))/len(ids),size=replicates).astype(np.int32)


class ClusterResampler:
    def __init__(self,cluster_ids,counts):
        self.ids=np.asarray(cluster_ids);self.counts=np.asarray(counts)
        if self.ids.ndim!=1 or not len(self.ids) or not np.isfinite(self.ids).all() or np.any(self.ids<0) or np.any(self.ids!=np.floor(self.ids)) or np.any(np.diff(self.ids)<=0):
            raise ValueError('Sorted unique nonnegative global barcode ids required')
        if self.counts.ndim!=2 or self.counts.shape[1]!=len(self.ids) or not len(self.counts) or not np.isfinite(self.counts).all() or np.any(self.counts<0) or np.any(self.counts!=np.floor(self.counts)) or np.any(self.counts.sum(axis=1)!=len(self.ids)):
            raise ValueError('One shared multinomial cluster-count vector per bootstrap draw required')

    def group(self,ids,delta):
        ids=np.asarray(ids);delta=np.asarray(delta)
        if ids.ndim!=1 or not len(ids) or delta.shape!=ids.shape or not np.isfinite(delta).all() or len(np.unique(ids))!=len(ids):raise ValueError('Unique aligned group ids and finite paired deltas required')
        positions=np.searchsorted(self.ids,ids)
        if np.any(positions>=len(self.ids)) or not np.array_equal(self.ids[positions],ids):raise ValueError('Every group barcode must belong to shared global clusters')
        weights=self.counts[:,positions];denominator=weights.sum(axis=1)
        return np.divide(weights@delta,denominator,out=np.full(len(weights),np.nan),where=denominator>0)


def aggregate(draw_arrays):
    values=np.asarray(draw_arrays,float)
    if values.ndim!=2 or not values.shape[0] or not values.shape[1]:raise ValueError('Aligned nonempty group bootstrap vectors required')
    return np.mean(values,axis=0)


def interval(draws,estimate):
    draws=np.asarray(draws,float);valid=draws[np.isfinite(draws)]
    if draws.ndim!=1 or not len(draws) or not np.isfinite(estimate):raise ValueError('Finite point estimate and nonempty draw vector required')
    return {'point_delta':float(estimate),'requested_draws':len(draws),'valid_draws':len(valid),
        'invalid_empty_group_draws':len(draws)-len(valid),
        'percentile_95_interval':np.quantile(valid,[.025,.975]).tolist() if len(valid) else None,
        'fraction_draws_delta_below_zero':float(np.mean(valid<0)) if len(valid) else None,
        'status':'ok_complete_resampling' if len(valid)==len(draws) else 'incomplete_empty_group_draws'}
