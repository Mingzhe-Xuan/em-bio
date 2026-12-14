"""Fresh-call MuSiC-family provider for the existing formal efficiency protocol."""
from pathlib import Path
from time import perf_counter
from .native import infer


class Provider:
    batch_dependent=True

    def __init__(self,method,*,author,rscript,r_library,output,seed=20261214):
        self.method=method;self.seed=seed;self.calls=0
        self.author=author;self.rscript=rscript;self.r_library=r_library;self.output=Path(output)

    def infer(self,queries,profile,source,types,seed,metadata=None):
        if metadata is None:raise ValueError('Exact original donor/library metadata required')
        self.calls+=1;start=perf_counter();dataset=metadata['dataset']
        q,valid,stopped,detail=infer(source,types,metadata['source_groups'],queries,metadata['query_ids'],len(metadata['components']),
            author=self.author,rscript=self.rscript,r_library=self.r_library,output=self.output/('fresh-call-'+str(self.calls)),
            mode=self.method,seed=self.seed,unit='single-cell' if dataset in ['kang','baron'] else 'RNA-library',
            excluded=metadata['original_case_audit'].get('donor') if dataset in ['kang','baron'] else None)
        detail['author_stopped_count']=int(stopped.sum());detail['finite_count']=int(valid.sum())
        detail['fresh_R_process_and_reference_statistics_charged']=True
        return q,valid,detail,perf_counter()-start
