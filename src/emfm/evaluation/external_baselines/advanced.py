"""Task adapters for unchanged statistical author implementations.

These functions see source measurements and query counts only. Labels used for
evaluation/calibration are deliberately absent from this interface.
"""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from scipy import sparse
from scipy.io import mmwrite

METHODS = ('rna-sieve', 'blade', 'bayesprism', 'bayesprism-full-rna', 'blend-emmap-core', 'blend-emmap-full-rna',
           'blend-default-full-rna', 'dcq-relative', 'dcq-positive-adaptation', 'mead-core','mead-native-weighted','buddi-author-core')


class NativeReadoutError(ValueError):
    def __init__(self,message,detail):
        super().__init__(message);self.author_detail=detail


def reference_moments(source, types, k, log_cpm=False):
    source=sparse.csr_matrix(source,dtype=float);types=np.asarray(types)
    if len(types)!=source.shape[0] or not np.isfinite(source.data).all() or np.any(source.data<0):
        raise ValueError('Actual nonnegative source rows and aligned types required')
    if log_cpm:
        totals=np.asarray(source.sum(axis=1)).ravel()
        if np.any(totals<=0):raise ValueError('CPM requires positive source libraries')
        source=source.multiply(1e6/totals[:,None]).tocsr();source.data=np.log1p(source.data)
    means=[];variances=[];counts=[]
    for j in range(k):
        y=source[types==j]
        if y.shape[0]<2:raise ValueError('Variance baseline requires at least two actual source units per type')
        mean=np.asarray(y.mean(axis=0)).ravel()
        var=np.maximum(np.asarray(y.multiply(y).mean(axis=0)).ravel()-mean**2,0)
        means.append(mean);variances.append(var);counts.append(y.shape[0])
    return np.column_stack(means),np.column_stack(variances),np.asarray(counts)[None,:]


def rna_readout(alpha, mass):
    alpha=np.asarray(alpha,float);mass=np.asarray(mass,float)
    if mass.shape not in [(alpha.shape[1],),alpha.shape] or np.any(mass<=0) or not np.isfinite(mass).all():
        raise ValueError('Explicit positive model RNA mass required for cell-to-RNA conversion')
    q=alpha*mass
    if np.any(q<0) or not np.isfinite(q).all() or np.any(q.sum(axis=1)<=0):raise ValueError('Invalid model coefficients')
    return q/q.sum(axis=1,keepdims=True)


def grouped_reference(source,types,groups,k):
    """Real donor/type or real pure-library groups; no matched donor invention."""
    types=np.asarray(types);groups=np.asarray(groups);rows=[];axis=[]
    if len(groups)!=len(types):raise ValueError('Actual source group axis required')
    for j in range(k):
        for group in sorted(set(groups[types==j].tolist())):
            rows.append(sparse.csr_matrix(source[(types==j)&(groups==group)].sum(axis=0)))
            axis.append(j)
    return sparse.vstack(rows,format='csr'),np.asarray(axis)


def mead_reference(source,types,groups,k,biological):
    source=sparse.csr_matrix(source,dtype=float);types=np.asarray(types);groups=np.asarray(groups)
    totals=np.asarray(source.sum(axis=1)).ravel();valid=totals>0
    x=source[valid].multiply(1/totals[valid,None]).tocsr();t=types[valid];g=groups[valid]
    if biological:
        paired=[v for v in sorted(set(g.tolist())) if all(np.any((g==v)&(t==j)) for j in range(k))]
        if len(paired)<2:raise ValueError('At least two actual complete biological donor/type reference groups required')
        values=np.stack([np.column_stack([np.asarray(x[(g==v)&(t==j)].mean(axis=0)).ravel() for j in range(k)]) for v in paired])
        mean=values.mean(axis=0);center=values-mean
        cov=np.einsum('ngk,ngl->gkl',center,center)/(len(paired)*(len(paired)-1))
        variance=np.column_stack([cov[:,i,j] for j in range(k) for i in range(k)])
        detail={'covariance':'Actual paired donor means, complete donor/type groups only; covariance of the reference mean','groups':paired}
    else:
        mean,var,n=reference_moments(x,t,k)
        variance=var*n/(n-1)/n
        detail={'covariance':'Independent technical source-library reference mean variances, native diagonal Vg interface; no biological donor claim'}
    return mean,variance,detail


def infer(method,root,rscript,x,profile,source,types,seed,metadata):
    k=profile.shape[1];cpu=max(1,int(os.environ.get('SLURM_CPUS_PER_TASK','1')))
    np.random.seed(seed);detail={'native_defaults_preserved':True,'source_unit':metadata.get('source_unit'),
                               'technical_references_are_not_cells':metadata.get('dataset') in ['cellbench','gse220605']}
    if method=='buddi-author-core':
        from .buddi import infer as buddi_infer
        return buddi_infer(root,x,source,types,k,seed,metadata)
    if method=='rna-sieve':
        sys.path.insert(0,str(root));algo=importlib.import_module('rnasieve.algo')
        mean,var,n=reference_moments(source,types,k);visible=np.any(x>0,axis=0)
        first,_=algo.find_mixtures(mean[visible].copy(),var[visible].copy(),n,x[:,visible].T,
                                  num_process=cpu)
        alpha,number,phi=first
        q=rna_readout(alpha,np.asarray(phi).sum(axis=0))
        detail.update(native_cell_coefficients=np.asarray(alpha).tolist(),estimated_cell_number=np.asarray(number).tolist(),
                      readout='native alpha times inferred phi gene mass, normalized to RNA; original nonzero-query filter',
                      selected_genes=int(visible.sum()))
        return q,np.ones(len(x),bool),detail
    if method=='blade':
        sys.path.insert(0,str(root));module=importlib.import_module('Deconvolution.BLADE')
        mean,var,n=reference_moments(source,types,k,log_cpm=True)
        # A zero log-variance gives an improper zero-scale prior in the author
        # model. The input adaptation selects defined priors using source only.
        visible=np.all(var>0,axis=1)
        if visible.sum()<k:raise ValueError('Insufficient source-variable genes for defined BLADE priors')
        y=x[:,visible].T/x.sum(axis=1)[None,:]*1e6
        model,_,setting,_=module.Framework(mean[visible],np.sqrt(var[visible]),y,Njob=cpu)
        alpha=module.ExpF(model.Beta,k)
        mass=np.exp(model.Nu+.5*np.square(model.Omega)[None,:,:]).sum(axis=1)
        q=rna_readout(alpha,mass)
        detail.update(native_cell_coefficients=np.asarray(alpha).tolist(),best_setting=setting,
                      selected_genes=int(visible.sum()),preprocessing='source-only log1p CPM mean/SD; require positive SD in every type',
                      readout='native ExpF times posterior lognormal RNA mass; normalized')
        return q,np.ones(len(x),bool),detail
    if method not in METHODS:raise ValueError('Unknown advanced author method')
    with tempfile.TemporaryDirectory(prefix='external-author-',dir=os.environ.get('TMPDIR')) as directory:
        folder=Path(directory)
        np.savetxt(folder/'profile.tsv',profile*1e6,delimiter='\t')
        np.savetxt(folder/'queries.tsv',x,delimiter='\t')
        if method=='mead-core':
            mean,var,unit=mead_reference(source,types,metadata['source_groups'],k,metadata.get('dataset') in ['kang','baron'])
            np.savetxt(folder/'profile.tsv',mean,delimiter='\t');np.savetxt(folder/'variance.tsv',var,delimiter='\t')
            detail.update(reference_uncertainty=unit,scope='Author MEAD_est unweighted point-estimation interface; not full vashr-weighted/SCE preprocessing pipeline')
        if method=='mead-native-weighted':
            if metadata.get('dataset') not in ['kang','baron']:
                raise ValueError('Native MEAD preprocessing/vashr requires biological donor references; technical libraries are not matched biological donors')
            groups=np.asarray(metadata['source_groups']);paired=[g for g in sorted(set(groups.tolist())) if all(np.any((groups==g)&(types==j)) for j in range(k))]
            if len(paired)<2:raise ValueError('Native MEAD requires at least two actual complete biological reference donors')
            np.savetxt(folder/'groups.tsv',groups,fmt='%s')
        if method in ['bayesprism','bayesprism-full-rna','mead-native-weighted']:reference,ref_types=source,types
        else:reference,ref_types=grouped_reference(source,types,metadata['source_groups'],k)
        if method!='mead-core':
            mmwrite(folder/'reference.mtx',sparse.coo_matrix(reference.T))
            np.savetxt(folder/'types.tsv',np.asarray(ref_types,int),fmt='%d')
        command=[str(rscript),'--vanilla',str(Path(__file__).resolve().parents[4]/'scripts/external_baselines/advanced_core.R'),method,str(root),str(folder),str(cpu),str(seed)]
        r=subprocess.run(command,capture_output=True,text=True,timeout=82800,env={**os.environ,'LC_ALL':'C'})
        if r.returncode:raise RuntimeError('Original '+method+' failed: '+r.stderr[-3000:])
        q=np.loadtxt(folder/'output.tsv',ndmin=2,delimiter='\t')
        flags=np.loadtxt(folder/'codes.tsv',ndmin=1)==0
        detail.update(command=command,R_stderr=r.stderr[-3000:],source_reference_rows=reference.shape[0])
        if (folder/'native.tsv').exists():detail['native_coefficients']=np.loadtxt(folder/'native.tsv',ndmin=2).tolist()
        if method in ['bayesprism','bayesprism-full-rna']:
            from .readouts import bayesprism_panel_audit,conditional_to_full_rna
            retained,audit=bayesprism_panel_audit(source,types,k,
                (folder/'selected-genes.txt').read_text().splitlines(),x)
            detail.update(audit)
            detail['native_model_panel']='Native outlier/source-support gene selection, final theta'
            detail['full_original_panel_readout_applied']=method=='bayesprism-full-rna'
            if method=='bayesprism-full-rna':
                q=conditional_to_full_rna(q,retained)
                detail['readout']='Full original-panel RNA extrapolation assuming raw pooled source type retained-RNA shares transfer to the updated query expression; native final theta retained'
            else:
                detail['readout']='Legacy native selected-panel final theta; not silently a full original-panel RNA estimate'
        if method in ['blend-emmap-full-rna','blend-default-full-rna']:
            from .readouts import reference_mixture_to_full_rna
            retained=np.loadtxt(folder/'retained.tsv',ndmin=1)
            weights=np.loadtxt(folder/'reference-weights.tsv',ndmin=2)
            q=reference_mixture_to_full_rna(q,[weights[:,ref_types==j] for j in range(k)],
                                          [retained[ref_types==j] for j in range(k)])
            detail.update(source_retained_reference_rna=retained.tolist(),native_reference_weights=weights.tolist(),
                          readout='Full original-panel RNA extrapolation under fixed full source profiles; native within-type reference mixtures invert visible-panel normalization. Native coefficients retained.')
        if method=='mead-native-weighted':
            from .readouts import conditional_to_full_rna
            retained=np.loadtxt(folder/'retained.tsv',ndmin=1)
            q=conditional_to_full_rna(q,retained)
            detail.update(source_retained_type_rna=retained.tolist(),readout='Original-panel RNA under explicit type-specific retained source RNA transfer assumption; native filtered-panel coefficients retained',
                          scope='Unedited native MEAD preprocessing, MEAD_getX vashr weights and MEAD_est point pipeline; calc_var=False only omits intervals; requires actual biological donors')
        if (folder/'details.txt').exists():detail['native_details']=(folder/'details.txt').read_text()
        if method=='dcq-relative':
            raise NativeReadoutError('DCQ native output is relative abundance, not an absolute simplex; native coefficients retained in author JSON',detail)
        return q,flags,detail
