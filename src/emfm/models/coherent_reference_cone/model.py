"""A common context changes each type differently, retaining physical RNA profiles."""
import numpy as np
from .geometry import coherent_geometry
from emfm.models.affine_reference_cone.fit import linear_certificate


class CoherentReferenceCone:
    def __init__(self,counts,baseline,aligned_reference,*,mode='affine',virtual_scale=None):
        y=np.asarray(counts,float)
        if y.ndim!=1 or not np.isfinite(y).all() or np.any(y<0) or y.sum()<=0 or not np.isfinite(y.sum()):raise ValueError('Finite nonnegative count weights required')
        self.context,self.audit,self.actual_profiles=coherent_geometry(baseline,aligned_reference,mode,virtual_scale=virtual_scale)
        self.genes,self.types=np.asarray(baseline).shape
        if len(y)!=self.genes:raise ValueError('Original count and gene axis required')
        self.counts=y;self.frequency=y/y.sum();self.profile_design=self.context.design*self.types

    def profiles(self,x):return (self.profile_design@np.asarray(x)).reshape(self.types,self.genes).T

    def from_reference_coordinates(self,rho):
        rho=np.asarray(rho,float)
        if rho.shape!=(self.actual_profiles.shape[2],) or not np.isfinite(rho).all() or abs(rho.sum()-1)>1e-8:raise ValueError('Normalized reference coordinates required')
        if self.audit['mode']=='simplex':return self.context.repair(rho)[0]
        profile=np.einsum('gkd,d->gk',self.actual_profiles,rho).T.reshape(-1)/self.types
        x=self.context.design.T@profile
        return self.context.repair(x)[0]

    def evaluate(self,theta,x):
        theta=np.asarray(theta,float);x=np.asarray(x,float);phi=self.profiles(x)
        if theta.shape!=(self.types,) or np.any(theta<0) or not np.isfinite(theta).all() or abs(theta.sum()-1)>1e-8 or np.min(self.context.constraint@x)<0 or abs(self.context.mass@x-1)>1e-8:raise ValueError('Feasible type fractions and physical context required')
        if not np.allclose(phi.sum(axis=0),1,rtol=0,atol=1e-8):raise ValueError('Every type profile must retain unit RNA mass')
        p=phi@theta;positive=self.frequency>0
        if not np.isfinite(p).all() or np.any(p[positive]<=0):raise FloatingPointError('Proper observed count probability required')
        ratio=np.zeros(self.genes);ratio[positive]=self.frequency[positive]/p[positive]
        allocation=ratio[:,None]*phi*theta[None,:]
        return {'objective':-float(self.frequency[positive]@np.log(p[positive])),'profiles':phi,'probability':p,
            'gradient_theta':-phi.T@ratio,'gradient_context':-self.profile_design.T@(theta[:,None]*ratio[None,:]).reshape(-1),
            'allocation':allocation,'type_profile_minimum':float(phi.min())}

    def stationarity(self,theta,x):
        answer=self.evaluate(theta,x);conditional=self.context.with_counts(answer['allocation'].T.reshape(-1),allow_fractional_counts=True)
        certificate=linear_certificate(conditional,x,norm_bound_mode='sharp')
        theta_gap=max(0.,float(answer['gradient_theta']@theta-answer['gradient_theta'].min()))
        return {'theta_gap':theta_gap,'context_gap':certificate.get('gap'),'context_certificate_valid':certificate['converged'],
            'context_linear_certificate':certificate,'is_joint_global_optimality_certificate':False}

    def local_type_identification(self,theta,x):
        answer=self.evaluate(theta,x);mass=self.context.mass
        if np.any(answer['probability']<=0):return {'local_type_identified':False,'status':'zero_probability_boundary_not_certified','global_identification_claim':False}
        _,_,vt=np.linalg.svd(mass[None,:],full_matrices=True);tangent=vt[1:].T
        derivative=self.profile_design.reshape(self.types,self.genes,-1)
        context_design=np.einsum('k,kgr->gr',theta,derivative)@tangent
        phi=answer['profiles'];matrix=np.column_stack([phi[:,:-1]-phi[:,-1,None],context_design])/np.sqrt(answer['probability'])[:,None]
        _,s,v=np.linalg.svd(matrix,full_matrices=len(matrix)<matrix.shape[1]);rank=int(np.sum(s>max(1e-12,s[0]*1e-8))) if len(s) else 0
        readout=np.column_stack([np.row_stack([np.eye(self.types-1),-np.ones(self.types-1)]),np.zeros((self.types,tangent.shape[1]))])
        effect=float(np.linalg.norm(readout@v[rank:].T)) if rank<matrix.shape[1] else 0.
        return {'local_type_identified':bool(effect<=1e-7),'local_type_nullspace_effect':effect,'local_parameter_rank':rank,
            'local_parameter_dimension':matrix.shape[1],'ambient_tangent_includes_infeasible_boundary_directions':True,'global_identification_claim':False}
