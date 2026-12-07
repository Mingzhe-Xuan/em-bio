"""Within-source independent-unit variation, keeping physical RNA depth fixed."""
import numpy as np
from scipy import sparse


def cluster_evidence_weights(units_by_type, ids_by_type, *, unit_label,
                             allow_fractional_counts=False):
    if not units_by_type or len(units_by_type)!=len(ids_by_type) or not unit_label:
        raise ValueError('Actual source unit matrices, identities and unit interpretation required')
    genes=None;weights=[];audits=[];seen=set()
    for groups,identities in zip(units_by_type,ids_by_type):
        if not groups or len(groups)!=len(identities):raise ValueError('Aligned actual source groups required')
        numerator=None;denominator=None;rows=[]
        for data,ids in zip(groups,identities):
            x=sparse.csr_matrix(data,dtype=float);ids=[str(i) for i in ids]
            if genes is None:genes=x.shape[1]
            if (x.shape[1]!=genes or genes<1 or len(ids)!=x.shape[0] or len(set(ids))!=len(ids)
                    or any(i in seen for i in ids) or not np.isfinite(x.data).all() or np.any(x.data<0)
                    or (not allow_fractional_counts and np.any(x.data!=np.rint(x.data)))):
                raise ValueError('Unique real unit identities and aligned nonnegative counts required; fractional needs permission')
            seen.update(ids)
            if numerator is None:numerator=np.zeros(genes);denominator=np.zeros(genes)
            depth=np.asarray(x.sum(axis=1)).ravel();total=float(depth.sum());mass=np.asarray(x.sum(axis=0)).ravel()
            if not np.isfinite(total) or total<=0:raise ValueError('Positive finite original source RNA exposure required')
            positive=int(np.sum(depth>0));eligible=positive>=2 and total>1
            if eligible:
                p=mass/total;squares=np.asarray(x.multiply(x).sum(axis=0)).ravel()
                cross=2*p*np.asarray(x.T@depth).ravel();last=p*p*float(depth@depth)
                residual=squares-cross+last
                roundoff=64*np.finfo(float).eps*np.maximum(1,np.abs(squares)+np.abs(cross)+np.abs(last))
                if np.any(residual < -roundoff):raise FloatingPointError('Independent-unit residual variance became negative')
                residual=np.maximum(residual,0)
                # Conditional random allocation of the observed gene molecules
                # among fixed unit depths is multivariate hypergeometric.
                expected=mass*np.maximum(total-mass,0)/(total-1)*(1-float(np.sum((depth/total)**2)))
                if not np.isfinite(residual).all() or not np.isfinite(expected).all():raise FloatingPointError('Finite source variance required')
                numerator+=residual;denominator+=expected
            rows.append({'units':len(ids),'positive_panel_RNA_units':positive,'original_RNA_exposure':total,
                         'eligible_for_within_source_variance':eligible})
        estimated=denominator>0;effect=np.ones(genes)
        effect[estimated]=np.maximum(1,numerator[estimated]/denominator[estimated])
        if not np.isfinite(effect).all():raise FloatingPointError('Finite source design effects required')
        w=1/effect;weights.append(w)
        audits.append({'groups':rows,'design_effect_by_gene':effect,'evidence_weight_by_gene':w,
            'estimated_genes':int(estimated.sum()),'unestimated_genes':int((~estimated).sum()),
            'observed_residual_square_sum':numerator,'molecular_null_expected_residual_square_sum':denominator,
            'downweighted_genes':int(np.sum(w<1)),'minimum_weight':float(w.min()),
            'median_weight':float(np.median(w)), 'same_gene_type_weight_across_sources':True})
    return weights,{'enabled':True,'unit':unit_label,'types':audits,
                   'unestimated_policy':'original count evidence weight one, not estimated precision',
                   'physical_RNA_exposures_changed':False,'exact_sampling_likelihood_claim':False,
                   'query_expression_or_truth_used':False,'standard_design_effect_is_novel':False}
