"""Actual aligned groups around an all-source baseline; no missing-profile padding."""
from copy import copy
import numpy as np
from scipy import sparse
from emfm.models.affine_reference_cone import AffineReferenceCone


class SimplexProfileContext:
    def __init__(self,profiles):
        self.genes,self.dimension=profiles.shape;self.types=1;self.templates=self.dimension
        self.design=profiles;self.mass=np.ones(self.dimension);self.anchor=np.full(self.dimension,1/self.dimension)
        self.constraint=np.row_stack([profiles,np.eye(self.dimension)]);self.anchor_contributions=self.constraint@self.anchor
        if np.min(self.anchor_contributions)<=0:raise ValueError('Positive all-source baseline and source-coordinate anchor required')
        self.scaled_sparse_constraint=sparse.csr_matrix(self.constraint/self.anchor_contributions[:,None])
        # The extra identity constraints make the coordinates a simplex, so norm <= 1.
        self.bases=[np.eye(self.dimension)];self.identification={'type_identified':True,'conditional_profile_only':True}
        self.counts=np.ones(self.genes);self.frequency=self.counts/self.genes;self.integer_counts_input=True

    def with_counts(self,counts,*,allow_fractional_counts=False):
        y=np.asarray(counts,float)
        if y.shape!=(self.genes,) or not np.isfinite(y).all() or np.any(y<0) or y.sum()<=0:raise ValueError('Conditional nonnegative counts required')
        if not allow_fractional_counts and np.any(y!=np.rint(y)):raise ValueError('Fractional E counts require explicit permission')
        result=copy(self);result.counts=y;result.frequency=y/y.sum();result.integer_counts_input=bool(np.all(y==np.rint(y)));return result

    def evaluate(self,x):
        x=np.asarray(x,float);p=self.design@x;positive=self.frequency>0
        if x.shape!=(self.dimension,) or not np.isfinite(x).all() or np.any(p[positive]<=0):raise FloatingPointError('Proper conditional context probability required')
        ratio=np.zeros(self.genes);ratio[positive]=self.frequency[positive]/p[positive]
        return {'objective':-float(self.frequency[positive]@np.log(p[positive])),'gradient':-self.design.T@ratio,
            'probability':p,'weights':np.array([p.sum()]),'type_contributions':p[None,:],
            'minimum_type_gene_contribution':float(np.min(self.constraint@x)),'mass_error':abs(float(self.mass@x-1))}

    def repair(self,x,*,feasibility_tolerance=1e-9):
        x=np.asarray(x,float).copy()
        if x.shape!=(self.dimension,) or not np.isfinite(x).all() or abs(x.sum()-1)>1e-7:raise ValueError('Numerically feasible conditional coordinates required')
        total=float(x.sum());x/=total;value=self.constraint@x
        if np.min(value)<-feasibility_tolerance:raise ValueError('Conditional profile/simplex constraints violated')
        target=1e-12*self.anchor_contributions;bad=value<target
        mix=float(np.max((target[bad]-value[bad])/(self.anchor_contributions[bad]-value[bad]))) if np.any(bad) else 0.
        if mix:mix=min(1.,mix+2e-15);x=(1-mix)*x+mix*self.anchor
        if np.min(self.constraint@x)<0:raise FloatingPointError('Conditional repair failed')
        return x,{'anchor_mixing':mix,'initial_mass':total,'initial_minimum_contribution':float(np.min(value)),'probabilities_clipped':False}

    def reference_coordinates(self,x):return {'conditional_source_coordinates':np.asarray(x),'conditional_profile_only':True}


def coherent_geometry(baseline,aligned_reference,mode,*,virtual_scale=None):
    base=np.asarray(baseline,float);r=np.asarray(aligned_reference,float)
    if (base.ndim!=2 or r.ndim!=3 or r.shape[:2]!=base.shape or min(r.shape)<1
        or not np.isfinite(base).all() or not np.isfinite(r).all() or np.any(base<=0) or np.any(r<=0)
        or not np.allclose(base.sum(axis=0),1,atol=1e-10,rtol=0) or not np.allclose(r.sum(axis=0),1,atol=1e-10,rtol=0)
        or mode not in ('simplex','affine')):raise ValueError('Normalized all-source baseline and actual complete aligned reference groups required')
    genes,types,groups=r.shape;contrast=r-r.mean(axis=2,keepdims=True);actual=base[:,:,None]+contrast
    if mode=='simplex':
        prepared=SimplexProfileContext(actual.transpose(1,0,2).reshape(types*genes,groups)/types);scale=None
    else:
        negative=contrast<0;limit=float(np.min(np.broadcast_to(base[:,:,None],r.shape)[negative]/(-contrast[negative]))) if np.any(negative) else 2.
        scale=min(1.,.5*limit) if virtual_scale is None else float(virtual_scale)
        virtual=base[:,:,None]+scale*contrast
        if not np.isfinite(scale) or scale<=0 or np.any(virtual<=0):raise ValueError('Strictly positive virtual coordinate basis required')
        ref=virtual.transpose(1,0,2).reshape(types*genes,1,groups)/types
        prepared=AffineReferenceCone(np.ones(types*genes),ref,allow_fractional_counts=True)
    return prepared,{'mode':mode,'actual_complete_groups':groups,'virtual_coordinate_scale':scale,
        'virtual_columns_are_not_added_data':True,'all_source_baseline_used':True},actual
