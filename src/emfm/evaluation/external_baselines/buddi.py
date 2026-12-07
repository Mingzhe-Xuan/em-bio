"""Explicit RNA-task adaptation of the unedited native BuDDI model core."""
import importlib,os,sys
import numpy as np
from scipy import sparse
from .advanced import grouped_reference


def source_pseudomixtures(source,types,groups,k,n,seed,biological):
    """Known proportions are generated from source RNA, never query labels."""
    ref,axis=grouped_reference(source,types,groups,k)
    types=np.asarray(types);groups=np.asarray(groups)
    ref_groups=np.asarray([g for j in range(k) for g in sorted(set(groups[types==j].tolist()))])
    total=np.asarray(ref.sum(axis=1)).ravel()
    if np.any(total<=0):raise ValueError('Positive actual source reference libraries required')
    profiles=ref.multiply(1/total[:,None]).tocsr()
    rng=np.random.default_rng(seed);labels=rng.dirichlet(np.ones(k),size=n)
    names=sorted(set(groups.tolist())) if biological else ['technical-source']
    if biological:
        names=[g for g in names if all(np.any((axis==j)&(ref_groups==g)) for j in range(k))]
        if len(names)<2:raise ValueError('Actual paired source donors required; never invent donor correspondence')
    sample=rng.integers(len(names),size=n);result=np.zeros((n,source.shape[1]))
    for j in range(k):
        candidates=np.flatnonzero(axis==j)
        if biological:
            lookup={g:int(np.flatnonzero((axis==j)&(ref_groups==g))[0]) for g in names}
            chosen=np.array([lookup[names[i]] for i in sample])
        else:chosen=rng.choice(candidates,size=n)
        result+=profiles[chosen].toarray()*labels[:,j,None]
    if not np.allclose(result.sum(axis=1),1):raise ValueError('Source mixture RNA conservation required')
    return result,labels,sample,names


def infer(root,x,source,types,k,seed,metadata):
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler
    cpu=max(1,int(os.environ.get('SLURM_CPUS_PER_TASK','1')))
    if not getattr(infer,'_threading_configured',False):
        tf.config.threading.set_intra_op_parallelism_threads(cpu)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        infer._threading_configured=True
    sys.path.insert(0,str(root));module=importlib.import_module('buddi.models.buddi3')
    tf.keras.backend.clear_session();np.random.seed(seed);tf.random.set_seed(seed)
    known,labels,donors,names=source_pseudomixtures(source,types,metadata['source_groups'],k,2048,seed,
                                                  metadata.get('dataset') in ['kang','baron'])
    unknown=np.asarray(x,float)/np.sum(x,axis=1,keepdims=True)
    combined=np.log1p(np.vstack([known,unknown])*1e6)
    transformed=MinMaxScaler().fit_transform(combined).astype(np.float32)
    known_x=transformed[:len(known)];unknown_x=transformed[len(known):]
    original_unknown=len(unknown_x)
    # The native internal train/validation sampler requires >=2 unknown rows.
    # Repetition permits this API; it creates no extra measured query or truth.
    if len(unknown_x)==1:unknown_x=np.repeat(unknown_x,2,axis=0)
    n_label=len(names)+original_unknown
    known_ids=np.eye(n_label,dtype=np.float32)[donors]
    unknown_ids=np.eye(n_label,dtype=np.float32)[len(names)+np.arange(original_unknown)]
    if original_unknown==1:unknown_ids=np.repeat(unknown_ids,2,axis=0)
    known_domain=np.tile([1.,0.],(len(known_x),1));unknown_domain=np.tile([0.,1.],(len(unknown_x),1))
    models=module.instantiate_model(source.shape[1],k,n_label,2,
              optim=tf.keras.optimizers.legacy.Adam(learning_rate=.0005))
    history=module.fit_model(*models,unknown_x,unknown_ids,unknown_domain,
                              known_x,labels.astype(np.float32),known_ids,known_domain,epochs=100,batch_size=500)
    q=models[-1].predict(unknown_x[:original_unknown],batch_size=500,verbose=0)
    return q,np.ones(len(q),bool),{
        'scope':'Unmodified native buddi3 instantiate_model/fit_model; explicit RNA-proportion task adaptation, not complete perturbation-analysis pipeline',
        'native_epochs':100,'native_batch_size':500,'known_source_pseudomixtures':2048,
        'training_history_batches':len(history[0]),'source_groups':names,
        'source_reference_unit':metadata.get('source_unit'),
        'transductive':True,'query_labels_used':False,
        'normalization':'log1p CPM, per-gene MinMax fit on source-generated known mixtures plus unlabeled observed queries',
        'single_query_repeated_only_for_native_sampler':original_unknown==1,
        'target':'Original-panel RNA contribution; generated source RNA proportions are known training labels',
        'tensorflow_version':tf.__version__}
