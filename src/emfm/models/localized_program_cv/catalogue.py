"""Source-only, auditable eligibility for coherent one-versus-background response."""
import numpy as np


def candidate_catalogue(groups,*,minimum_genes=4):
    g=np.asarray(groups)
    if (g.ndim!=1 or not np.issubdtype(g.dtype,np.integer) or len(g)==0
        or not np.array_equal(np.unique(g),np.arange(len(np.unique(g)))) or type(minimum_genes) is not int or minimum_genes<4):
        raise ValueError('Contiguous source gene groups and at least four genes per response required')
    result=[{'name':'stable','eligible':True,'partition':np.zeros(len(g),dtype=int),'response_genes':0,'reason':'unchanged_count_model'}]
    for j,n in enumerate(np.bincount(g)):
        eligible=n>=minimum_genes and len(g)-n>=minimum_genes
        result.append({'name':'local_'+str(j),'eligible':bool(eligible),'partition':np.asarray(g==j,dtype=int) if eligible else None,
            'response_genes':int(n),'reason':'source_supports_two_genes_per_half' if eligible else 'insufficient_response_or_background_gene_replication'})
    return result
