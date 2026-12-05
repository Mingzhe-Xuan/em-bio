"""Released-count predictive tasks and nested post-observation masks only."""
import hashlib
import math
import re
import numpy as np
import pandas as pd


def global_clone_folds(columns,seed,fractions):
    if len(fractions)!=3 or any(v<0 for v in fractions) or not np.isclose(sum(fractions),1.,rtol=0,atol=1e-12):raise ValueError('Three normalized split fractions required')
    boundaries=np.cumsum(fractions)
    values=[int.from_bytes(hashlib.sha256((str(seed)+':'+str(i)).encode()).digest()[:8],'big')/2**64 for i in range(columns)]
    return np.searchsorted(boundaries,np.asarray(values),side='right').clip(max=2).astype(np.int8)


def finite_joint_thinning_prediction(joint,observed,keep_probability):
    """Exact finite mathematical reference, not an estimator of the joint law."""
    if type(observed) is not int or observed<0 or not 0<keep_probability<=1:raise ValueError('Count and positive keep probability required')
    if not np.isclose(sum(joint.values()),1.,rtol=0,atol=1e-12):raise ValueError('Normalized supplied joint distribution required')
    masses={}
    for (early,late),p in joint.items():
        if type(early) is not int or type(late) is not int or early<0 or late<0 or not math.isfinite(p) or p<0:raise ValueError('Finite nonnegative joint counts/probabilities required')
        if early<observed:continue
        value=p*math.comb(early,observed)*keep_probability**observed*(1-keep_probability)**(early-observed)
        masses[late]=masses.get(late,0.)+value
    total=sum(masses.values())
    return {'status':'ok_known_joint' if total else 'unsupported_observation',
            'probabilities':{y:p/total for y,p in masses.items()} if total else None}


def build_count_tasks(matrix,metadata,plan):
    keep=np.asarray(plan['keep_probabilities'],dtype=float)
    if keep.ndim!=1 or not len(keep) or not np.isfinite(keep).all() or keep[0]!=1 or np.any(keep<=0) or np.any(np.diff(keep)>=0):
        raise ValueError('Strictly decreasing positive keep probabilities starting at one required')
    if type(plan['mask_replicates']) is not int or plan['mask_replicates']<1 or type(plan['minimum_observed_early']) is not int or plan['minimum_observed_early']<1:
        raise ValueError('Positive mask replicate count and early-only threshold required')
    required={'Library','Time point','Starting population','Well'}
    if not required.issubset(metadata.columns) or matrix.shape[0]!=len(metadata):raise ValueError('Aligned author count/metadata rows required')
    matrix=matrix.tocsr();membership=np.diff(matrix.indptr)
    if matrix.shape[1]<1 or np.any(matrix.data!=1) or np.any(membership>1):raise ValueError('Binary unambiguous released barcode membership required')
    frame=metadata.copy();partitions=[]
    for library in frame['Library']:
        match=[rule['id'] for rule in plan['cohort_rules'] if re.search(rule['regex'],str(library))]
        if len(match)>1:raise ValueError('Overlapping partition rules')
        partitions.append(match[0] if match else 'unassigned')
    frame['partition']=partitions;times=pd.to_numeric(frame['Time point'],errors='raise').to_numpy()
    wells=pd.to_numeric(frame['Well'],errors='raise').to_numpy();columns=matrix.shape[1]
    folds=global_clone_folds(columns,plan['split_seed'],plan['split_fractions']);tasks=[]
    for partition in [rule['id'] for rule in plan['cohort_rules']]:
        partition_mask=frame['partition'].eq(partition).to_numpy()
        populations=sorted(map(str,frame.loc[partition_mask,'Starting population'].unique()))
        if len(populations)!=1:raise ValueError('One observed starting-population label per declared task domain required')
        for well in plan['well_sets']:
            early_mask=partition_mask&(times==plan['early_time'])&(wells==well)
            late_mask=partition_mask&(times==plan['late_time'])&(wells==well)
            early_rows=np.flatnonzero(early_mask&(membership==1))
            early_columns=matrix[early_rows].indices.copy()
            X=np.bincount(early_columns,minlength=columns).astype(np.int64)
            Y=np.asarray(matrix[late_mask].sum(axis=0)).ravel().astype(np.int64)
            rng=np.random.default_rng(plan['mask_seed']+1000*len(tasks))
            uniforms=rng.random((plan['mask_replicates'],len(early_rows)))
            masked=np.zeros((plan['mask_replicates'],len(plan['keep_probabilities']),columns),dtype=np.int64)
            coverage=[]
            for rep in range(plan['mask_replicates']):
                for j,keep in enumerate(plan['keep_probabilities']):
                    masked[rep,j]=np.bincount(early_columns[uniforms[rep]<keep],minlength=columns)
                    eligible=masked[rep,j]>=plan['minimum_observed_early']
                    for fold,name in enumerate(('train','validation','test')):
                        selected=eligible&(folds==fold)
                        coverage.append({'replicate':rep,'keep_probability':keep,'split':name,
                            'eligible_clones':int(selected.sum()),'late_zero':int(np.count_nonzero(selected&(Y==0)))})
            base=X>=plan['minimum_observed_early']
            meta={'task_id':partition+'--wellset'+str(well),'partition':partition,'starting_population':populations[0],
                'well_set':well,'early_time':plan['early_time'],'late_time':plan['late_time'],
                'early_libraries':sorted(map(str,frame.loc[early_mask,'Library'].unique())),
                'late_libraries':sorted(map(str,frame.loc[late_mask,'Library'].unique())),
                'early_cells':int(early_mask.sum()),'early_clone_labeled_cells':len(early_rows),
                'late_clone_labeled_cells':int(Y.sum()),'released_clone_columns':columns,
                'base_eligible_clones':int(base.sum()),'base_eligible_late_zero':int(np.count_nonzero(base&(Y==0))),
                'source_count_maxima':{'early':int(X.max()),'late':int(Y.max())},'coverage':coverage,
                'physical_cohort_mapping_verified':False,'biological_replication_from_masks':False}
            tasks.append({'meta':meta,'arrays':{'base_observed_early':X,'observed_late':Y,'global_clone_fold':folds,
                'early_cell_rows':early_rows,'early_clone_columns':early_columns,'cell_uniform_draws':uniforms,'masked_observed_early':masked}})
    if len(tasks)!=plan['expected_tasks']:raise ValueError('Every predeclared task required')
    return tasks
