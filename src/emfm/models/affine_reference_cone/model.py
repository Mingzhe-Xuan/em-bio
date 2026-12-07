"""Nonnegative type contributions in existing reference linear spans."""
import numpy as np
from copy import copy
from scipy.linalg import block_diag
from scipy import sparse


class AffineReferenceCone:
    def __init__(self,counts,reference,*,rank_tolerance=1e-12,identification_tolerance=1e-10,allow_fractional_counts=False):
        y=np.asarray(counts,float);r=np.asarray(reference,float)
        if (y.ndim!=1 or not np.isfinite(y).all() or not np.isfinite(y.sum()) or np.any(y<0) or (not allow_fractional_counts and np.any(y!=np.rint(y))) or y.sum()<=0
            or r.ndim!=3 or r.shape[0]!=len(y) or min(r.shape)<1 or not np.isfinite(r).all() or np.any(r<=0)
            or not np.allclose(r.sum(axis=0),1.,rtol=0,atol=1e-10)
            or not 0<rank_tolerance<1 or not 0<identification_tolerance<1):
            raise ValueError('Raw integer counts and positive normalized gene/type/reference profiles required')
        self.counts=y;self.frequency=y/y.sum();self.reference=r;self.genes,self.types,self.templates=r.shape
        self.integer_counts_input=bool(np.all(y==np.rint(y)))
        self.rank_tolerance=rank_tolerance;self.identification_tolerance=identification_tolerance
        self.bases=[];self.slices=[];self.type_singular_values=[];self.reference_projection_errors=[];offset=0
        for k in range(self.types):
            u,s,_=np.linalg.svd(r[:,k,:],full_matrices=False);rank=int(np.sum(s>s[0]*rank_tolerance));q=u[:,:rank]
            self.bases.append(q);self.slices.append(slice(offset,offset+rank));offset+=rank
            self.type_singular_values.append(s);self.reference_projection_errors.append(float(np.max(np.abs(r[:,k,:]-q@(q.T@r[:,k,:])))))
        self.dimension=offset;self.design=np.column_stack(self.bases)
        self.constraint=block_diag(*self.bases);self.sparse_constraint=sparse.csr_matrix(self.constraint)
        self.readout=np.zeros((self.types,offset))
        for k,(q,sl) in enumerate(zip(self.bases,self.slices)):self.readout[k,sl]=q.sum(axis=0)
        self.mass=self.readout.sum(axis=0)
        self.anchor=self.from_joint_weights(np.full((self.types,self.templates),1/(self.types*self.templates)))
        self.anchor_contributions=self.constraint@self.anchor
        gram=self.constraint.T@self.constraint
        self.orthonormal_error=float(np.max(np.abs(gram-np.eye(offset))))
        if self.orthonormal_error>1e-10 or np.min(self.anchor_contributions)<=0 or max(self.reference_projection_errors)>1e-10:
            raise ValueError('Stable reference span and strictly positive physical anchor required')
        self.scaled_sparse_constraint=self.sparse_constraint.multiply((1/self.anchor_contributions)[:,None]).tocsr()
        _,s,v=np.linalg.svd(self.design,full_matrices=self.genes<offset);rank=int(np.sum(s>s[0]*identification_tolerance))
        null=v[rank:].T;effect=float(np.linalg.norm(self.readout@null,ord=2)) if null.shape[1] else 0.
        self.identification={'design_rank':rank,'design_columns':offset,'design_singular_values':s,
            'type_readout_nullspace_effect':effect,'type_identified':bool(effect<=1e-8),
            'rank_tolerance':rank_tolerance,'identification_tolerance':identification_tolerance,
            'type_reference_ranks':[q.shape[1] for q in self.bases],
            'orthonormal_error':self.orthonormal_error,'reference_projection_errors':self.reference_projection_errors}

    def from_joint_weights(self,weights):
        w=np.asarray(weights,float)
        if w.shape!=(self.types,self.templates) or not np.isfinite(w).all() or np.any(w<0) or abs(w.sum()-1)>1e-8:
            raise ValueError('Original feasible type/template RNA weights required')
        return np.concatenate([q.T@(self.reference[:,k,:]@w[k]) for k,q in enumerate(self.bases)])

    def with_counts(self,counts,*,allow_fractional_counts=False):
        y=np.asarray(counts,float)
        if (y.shape!=(self.genes,) or not np.isfinite(y).all() or np.any(y<0) or y.sum()<=0
            or not np.isfinite(y.sum()) or (not allow_fractional_counts and np.any(y!=np.rint(y)))):
            raise ValueError('Aligned finite count weights required; fractional weights need explicit permission')
        result=copy(self);result.counts=y;result.frequency=y/y.sum();result.integer_counts_input=bool(np.all(y==np.rint(y)))
        return result

    def evaluate(self,coordinates):
        b=np.asarray(coordinates,float)
        if b.shape!=(self.dimension,) or not np.isfinite(b).all():raise ValueError('Finite span coordinates required')
        eta=(self.constraint@b).reshape(self.types,self.genes);p=eta.sum(axis=0);positive=self.frequency>0
        if not np.isfinite(p).all() or np.any(p[positive]<=0):raise FloatingPointError('Positive finite probability required at every observed gene; no clipping')
        score=-float(self.frequency[positive]@np.log(p[positive]));ratio=np.zeros(self.genes);ratio[positive]=self.frequency[positive]/p[positive]
        gradient=-self.design.T@ratio
        if not np.isfinite(score) or not np.isfinite(gradient).all():raise FloatingPointError('Finite proper likelihood and gradient required')
        return {'objective':score,'gradient':gradient,'probability':p,'type_contributions':eta,
            'weights':eta.sum(axis=1),'minimum_type_gene_contribution':float(np.min(eta)),
            'mass_error':float(abs(eta.sum()-1))}

    def repair(self,coordinates,*,feasibility_tolerance=1e-9):
        b=np.asarray(coordinates,float).copy()
        if b.shape!=(self.dimension,) or not np.isfinite(b).all():raise ValueError('Finite proposal required')
        mass=float(self.mass@b)
        if abs(mass-1)>1e-7 or mass<=0:raise ValueError('Proposal outside numerical mass tolerance')
        b/=mass;eta=self.constraint@b
        if np.min(eta)<-feasibility_tolerance:raise ValueError('Proposal violates typewise physical constraints')
        target=1e-12*self.anchor_contributions;bad=eta<target
        mixing=float(np.max((target[bad]-eta[bad])/(self.anchor_contributions[bad]-eta[bad]))) if np.any(bad) else 0.
        if mixing:mixing=min(1.,mixing+2e-15);b=(1-mixing)*b+mixing*self.anchor
        check=self.constraint@b
        if np.min(check)<0 or abs(self.mass@b-1)>1e-10:raise FloatingPointError('Parameter repair failed physical constraints')
        return b,{'anchor_mixing':mixing,'initial_minimum_contribution':float(np.min(eta)),'initial_mass':mass,
            'probabilities_clipped':False}

    def reference_coordinates(self,coordinates):
        b=np.asarray(coordinates,float);coeff=[];negative=[];unique=[];errors=[]
        for k,(q,sl) in enumerate(zip(self.bases,self.slices)):
            eta=q@b[sl];w=np.linalg.lstsq(self.reference[:,k,:],eta,rcond=self.rank_tolerance)[0]
            coeff.append(w);negative.append(float(np.maximum(-w,0).sum()));unique.append(q.shape[1]==self.templates)
            errors.append(float(np.max(np.abs(self.reference[:,k,:]@w-eta))))
        return {'minimum_norm_reference_coordinates':np.stack(coeff),'negative_coordinate_mass':negative,
            'reference_coordinates_unique_by_type':unique,'reference_coordinate_reconstruction_errors':errors,
            'negative_mass_is_only_descriptive_when_coordinates_nonunique':True}
