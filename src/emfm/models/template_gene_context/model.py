"""Type-specific reference templates under shared multiplicative gene effects."""
import numpy as np
from emfm.models.gene_context import GeneContextMixture


class TemplateGeneContext(GeneContextMixture):
    def __init__(self,counts,reference,basis,*,prior_precision=1.):
        reference=np.asarray(reference,float)
        if reference.ndim!=3 or min(reference.shape)<1:raise ValueError('Gene/type/template reference tensor required')
        self.biological_types=reference.shape[1];self.templates=reference.shape[2]
        super().__init__(counts,reference.reshape(reference.shape[0],-1),basis,prior_precision=prior_precision)

    def Q(self,beta,allocation):
        allocation=np.asarray(allocation,float)
        if allocation.shape!=self.reference.shape or not np.isfinite(allocation).all() or np.any(allocation<0) or not np.allclose(allocation.sum(axis=1),self.q,rtol=0,atol=1e-10):
            raise ValueError('Complete normalized E-step gene/type/template allocation required')
        profile,normalizer=self.profiles(beta);weights=allocation.sum(axis=0);means=profile.T@self.basis
        value=float(self.q@(self.basis@beta)-weights@normalizer-.5*self.penalty*(beta@beta))
        gradient=self.basis.T@self.q-means.T@weights-self.penalty*beta
        hessian=(self.basis.T@((profile@weights)[:,None]*self.basis)
            -(means.T*weights)@means+self.penalty*np.eye(self.rank))
        return value,gradient,(hessian+hessian.T)/2

    def type_fractions(self,weights):
        weights=np.asarray(weights,float)
        if weights.shape!=(self.types,) or not np.isfinite(weights).all() or np.any(weights<0) or not np.isclose(weights.sum(),1.,rtol=0,atol=1e-8):
            raise ValueError('Valid joint type/template RNA simplex required')
        return weights.reshape(self.biological_types,self.templates).sum(axis=1)

    def marginal_linearized_rank(self,weights,beta):
        answer=self.evaluate(weights,beta);profile=answer['profile'];means=profile.T@self.basis
        context=np.einsum('gc,c,gcr->gr',profile,weights,self.basis[:,None,:]-means[None,:,:])
        tangent=np.c_[profile[:,:-1]-profile[:,-1,None],context]/np.sqrt(answer['probability'])[:,None]
        _,singular,right=np.linalg.svd(tangent,full_matrices=tangent.shape[0]<tangent.shape[1])
        tolerance=max(1e-12,float(np.max(singular,initial=0.))*1e-8);rank=int(np.sum(singular>tolerance));null=right[rank:]
        component_types=np.arange(self.types)//self.templates
        aggregation=np.eye(self.biological_types)[component_types].T
        mapping=np.c_[aggregation[:,:-1]-aggregation[:,-1,None],np.zeros((self.biological_types,self.rank))]
        coupling=mapping@null.T
        return {'linearized_joint_data_rank':rank,'linearized_joint_parameter_dimension':tangent.shape[1],
            'linearized_nullspace_type_coupling_norm':float(np.linalg.norm(coupling)),
            'linearized_type_invariant_over_data_nullspace':bool(np.linalg.norm(coupling)<=1e-7),
            'joint_zero_weight_components':int(np.sum(np.asarray(weights)<=1e-12)),
            'ambient_tangent_includes_infeasible_boundary_directions':True,'not_global_or_boundary_identification_certificate':True}
