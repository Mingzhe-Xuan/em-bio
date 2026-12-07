"""Independent program RNA origins, aggregated in the original observed RNA target."""
from time import perf_counter
import numpy as np
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from emfm.models.count_mixture import fit_count_mixture
from emfm.models.shared_program_deconvolution import ProgramFitSettings


def type_readout_identification(profiles,types,templates,positive):
    a=np.row_stack([profiles[np.asarray(positive,bool)],np.ones(profiles.shape[1])])
    _,s,right=np.linalg.svd(a,full_matrices=len(a)<a.shape[1]);rank=int(np.sum(s>max(1e-12,s[0]*1e-10)))
    readout=np.eye(types)[np.repeat(np.arange(types),templates)].T
    effect=float(np.linalg.norm(readout@right[rank:].T)) if rank<profiles.shape[1] else 0.
    return {'numerical_support_type_readout_identified':effect<=1e-8,'nullspace_type_effect':effect,'support_rank':rank,
        'component_count':profiles.shape[1],'rank_relative_tolerance':1e-10,
        'scope':'Sufficient affine-nullspace condition for type readout uniqueness over same observed-support probabilities and total mass; numerical rank, not confidence coverage'}


class ProgramwiseRNA:
    def __init__(self,counts,reference,groups,*,allow_fractional_counts=False):
        y=np.asarray(counts,float);r=np.asarray(reference,float);g=np.asarray(groups)
        if (y.ndim!=1 or y.size<1 or not np.isfinite(y).all() or np.any(y<0) or y.sum()<=0 or not np.isfinite(y.sum())
            or (not allow_fractional_counts and np.any(y!=np.rint(y))) or r.ndim not in (2,3) or r.shape[0]!=len(y)
            or not np.isfinite(r).all() or np.any(r<=0) or not np.allclose(r.sum(axis=0),1,atol=1e-10,rtol=0)
            or g.shape!=y.shape or not np.issubdtype(g.dtype,np.integer) or not np.array_equal(np.unique(g),np.arange(len(np.unique(g))))):
            raise ValueError('Nonnegative original counts, positive normalized references and contiguous source groups required; fractional weights need explicit permission')
        self.counts=y;self.frequency=y/y.sum();self.types=r.shape[1];self.templates=r.shape[2] if r.ndim==3 else 1
        self.reference=r.reshape(len(y),-1);self.groups=g.copy();self.blocks=[];self.integer_counts_input=bool(np.all(y==np.rint(y)))
        for m in np.unique(g):
            mask=g==m;block=self.reference[mask];mass=block.sum(axis=0);conditional=block/mass
            self.blocks.append({'group':int(m),'gene_mask':mask,'reference':conditional,'source_group_mass':mass,
                'observed_fraction':float(self.frequency[mask].sum()),'identification':type_readout_identification(conditional,self.types,self.templates,y[mask]>0)})

    def evaluate(self,conditional_weights):
        if len(conditional_weights)!=len(self.blocks):raise ValueError('All original program weights required')
        p=np.zeros(len(self.counts));weights=np.zeros((self.types,self.templates));conditional_loss=0.;gap=0.;block_gaps=[]
        for block,w in zip(self.blocks,conditional_weights):
            fraction=block['observed_fraction'];w=np.asarray(w,float)
            if w.shape!=(self.types*self.templates,) or not np.isfinite(w).all() or np.any(w<0) or abs(w.sum()-1)>1e-8:raise ValueError('Every conditional source simplex required')
            mask=block['gene_mask'];profile=block['reference'];prob=profile@w;p[mask]=fraction*prob
            if fraction:
                q=self.frequency[mask]/fraction;value=-float(q@np.log(prob));gradient=-profile.T@(q/prob);local_gap=max(0.,float(gradient@w-gradient.min()))
                conditional_loss+=fraction*value;gap+=fraction*local_gap
            else:local_gap=0.
            block_gaps.append(local_gap);weights+=fraction*w.reshape(self.types,self.templates)
        positive=self.counts>0;objective=-float(self.frequency[positive]@np.log(p[positive]))
        return {'weights':weights.sum(axis=1),'joint_weights':weights,'probability':p,'negative_log_score_per_read':objective,
            'weighted_conditional_loss':conditional_loss,'global_convex_gap_per_read':gap,'block_gaps':block_gaps}


def fit_programwise(prepared,*,solver='direct',settings=None,max_em_maps=20000,em_tolerance=1e-10):
    settings=settings or ProgramFitSettings();started=perf_counter();records=[];answers=[];failed=False
    if solver not in ('direct','em','squarem'):raise ValueError('Explicit same-family direct, EM or SQUAREM solver required')
    for block in prepared.blocks:
        before=perf_counter();mask=block['gene_mask'];profile=block['reference'];identification=block['identification']
        if block['observed_fraction']==0:
            result={'converged':True,'status':'zero_observed_group_has_zero_target_contribution','component_weights':np.full(profile.shape[1],1/profile.shape[1]),'objective_history_per_read':[]}
        else:
            try:
                if solver=='direct':result=fit_strict_free(TemplateGeneContext(prepared.counts[mask],profile.reshape(mask.sum(),prepared.types,prepared.templates),np.empty((mask.sum(),0))),settings=settings)
                else:
                    result=fit_count_mixture(prepared.counts[mask],profile,solver=solver,max_iter=max_em_maps,tol=em_tolerance)
                    result={**result,'component_weights':result['weights'],'status':'EM_fixed_point' if result['converged'] else 'EM_budget_exhausted'}
            except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
                result={'converged':False,'status':'fit_exception','error':type(exc).__name__+': '+str(exc)}
        if 'component_weights' in result:answers.append(np.asarray(result['component_weights']))
        else:failed=True
        records.append({'group':block['group'],'observed_fraction':block['observed_fraction'],'identification':identification,'fit':result,'seconds':perf_counter()-before})
    if failed:return {'converged':False,'status':'block_fit_failed','blocks':records,'seconds':perf_counter()-started}
    answer=prepared.evaluate(answers);identified=all(b['observed_fraction']==0 or b['identification']['numerical_support_type_readout_identified'] for b in prepared.blocks)
    passes=all(b['fit']['converged'] for b in records) and answer['global_convex_gap_per_read']<=settings.score_tolerance and identified
    return {**answer,'conditional_component_weights':answers,'converged':bool(passes),'status':'global_convex_gap_and_type_readout_passed' if passes else 'failed_gap_or_type_readout',
        'global_objective_lower_bound_per_read':answer['negative_log_score_per_read']-answer['global_convex_gap_per_read'],'blocks':records,
        'solver':solver,'seconds':perf_counter()-started,'integer_counts_input':prepared.integer_counts_input,'global_convex_model':True,
        'gap_scope':'Weighted conditional product-simplex bounds; observed group masses are at their exact multinomial optimum',
        'fraction_definition':'original selected-panel post-response RNA-source shares; observed group mass times conditional RNA origin, not average cell fractions',
        'target_truth_used_for_inference':False,'novel_algorithm_claim':False}
