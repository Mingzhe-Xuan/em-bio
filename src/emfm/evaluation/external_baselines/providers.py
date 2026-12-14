from pathlib import Path
import os,subprocess,tempfile
from time import perf_counter
import numpy as np
from emfm.models.author_emixed import author_emixed_rna
from emfm.models.author_dwls import load_author_dwls
from emfm.models.count_mixture import fit_count_mixture
from .io import author_source


def source_cpm(source,types,k):
    totals=np.asarray(source.sum(axis=1)).ravel();valid=totals>0
    x=source[valid].multiply(1e6/totals[valid,None]).tocsr();t=types[valid]
    means=[];mad=[]
    for j in range(k):
        y=x[t==j].toarray()
        if len(y)==0:raise ValueError('Actual positive-library source measurements for every type required')
        means.append(y.mean(axis=0));center=np.median(y,axis=0)
        mad.append(np.median(np.abs(y-center),axis=0))
    return np.column_stack(means),np.column_stack(mad)


class Provider:
    def __init__(self,method,source_cache,archive_cache,rscript,seed=20261208,*,epic_maxit=None):
        self.method,self.source_cache,self.archive_cache,self.rscript,self.seed=method,source_cache,archive_cache,rscript,seed
        if epic_maxit is not None and (method!='epic-variance' or type(epic_maxit) is not int or epic_maxit<1):
            raise ValueError('An explicit positive iteration budget is supported for EPIC variance recovery')
        self.epic_maxit=epic_maxit
        self.source_record={}
        from .advanced import METHODS
        from .frozen import METHODS as FROZEN_METHODS
        if method in FROZEN_METHODS:
            from .frozen import FrozenNNLS
            self.frozen=FrozenNNLS(method,archive_cache)
        self.batch_dependent=method in METHODS
        self.batch_dependent=self.batch_dependent or method in FROZEN_METHODS
        if method in METHODS:
            key={'blend-emmap-core':'blend','blend-emmap-full-rna':'blend','blend-default-full-rna':'blend',
                 'bayesprism-full-rna':'bayesprism',
                 'dcq-relative':'dcq','dcq-positive-adaptation':'dcq','mead-core':'mead','mead-native-weighted':'mead','buddi-author-core':'buddi'}.get(method,method)
            self.author_root,self.source_record=author_source(key,source_cache)
        if method.startswith('epic'):
            self.author_root,self.source_record=author_source('epic',source_cache)
        if method.startswith('dwls'):
            self.solver,self.source_record=load_author_dwls(archive_cache,'configs/deconversation-dwls-source-v1.json')

    def infer(self,queries,profile,source,types,seed,metadata=None):
        start=perf_counter();x=np.asarray(queries,float);k=profile.shape[1];details={}
        from .advanced import METHODS,infer
        if hasattr(self,'frozen'):
            q,eligible,details=self.frozen.infer(x,profile,source,types,metadata)
        elif self.method in METHODS:
            q,eligible,details=infer(self.method,self.author_root,self.rscript,x,profile,source,types,seed,metadata or {})
            details['author']=self.source_record
        elif self.method=='emixed-rna':
            result=author_emixed_rna(x,profile,self.archive_cache,self.rscript)
            q=result['native_read_fractions'];eligible=np.ones(len(x),bool)
            details={a:b for a,b in result.items() if a not in ['native_read_fractions','paper_cell_size_corrected_fractions']}
        elif self.method.startswith('dwls'):
            signature=profile*1e6
            if self.method=='dwls-mean-cpm':signature,_=source_cpm(source,types,k)
            visible=np.any(signature>0,axis=1);values=[]
            for row in x:
                np.random.seed(seed)
                values.append(np.asarray(self.solver(signature[visible],row[visible]/row.sum()*1e6),float))
            q=np.stack(values);eligible=np.ones(len(q),bool)
            details={'author':self.source_record,'signature':self.method,'original_defaults_preserved':True,
                     'zero_reference_genes_removed':int((~visible).sum())}
        elif self.method.startswith('epic'):
            variability=None
            if self.method=='epic-variance':_,variability=source_cpm(source,types,k)
            with tempfile.TemporaryDirectory(prefix='epic-author-') as directory:
                folder=Path(directory)
                np.savetxt(folder/'profile.tsv',profile*1e6,delimiter='\t')
                np.savetxt(folder/'queries.tsv',x/x.sum(axis=1,keepdims=True)*1e6,delimiter='\t')
                if variability is not None:np.savetxt(folder/'variability.tsv',variability,delimiter='\t')
                command=[str(self.rscript),'--vanilla',str(Path(__file__).resolve().parents[4]/'scripts/external_baselines/author_core.R'),self.method,str(self.author_root),str(folder)]
                if self.epic_maxit is not None:command.append(str(self.epic_maxit))
                r=subprocess.run(command,capture_output=True,text=True,timeout=7200,env={**os.environ,'LC_ALL':'C'})
                if r.returncode:raise RuntimeError('Original EPIC failed: '+r.stderr[-2000:])
                q=np.loadtxt(folder/'output.tsv',ndmin=2,delimiter='\t')
                codes=np.loadtxt(folder/'codes.tsv',ndmin=1);eligible=codes==0
                details={'author':self.source_record,'convergence_codes':codes.tolist(),'R_stderr':r.stderr[-2000:],
                         'withOtherCells':False,'readout':'mRNAProportions, no assumed default cell size',
                         'variability':'Source-only CPM median absolute deviation' if variability is not None else 'Author-supported equal weights'}
                if self.epic_maxit is not None:
                    details['optimizer_maxit']=self.epic_maxit
                    details['optimizer_messages']=(folder/'messages.tsv').read_text().splitlines()
        elif self.method=='count-pooled-squarem':
            fits=[fit_count_mixture(row,profile,solver='squarem',max_iter=2000,tol=1e-10) for row in x]
            q=np.stack([f['weights'] for f in fits]);eligible=np.array([f['converged'] for f in fits])
            details={'solver':'Original count SQUAREM replay'}
        else:raise ValueError('Unsupported author provider: '+self.method)
        if q.shape!=(len(x),k) or not np.isfinite(q).all() or np.any(q<0) or not np.allclose(q.sum(axis=1),1,atol=1e-6,rtol=0):
            raise ValueError('Author output must be finite, nonnegative and aligned original type simplex')
        return q,eligible,details,perf_counter()-start
