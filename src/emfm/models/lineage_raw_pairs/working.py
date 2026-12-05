"""Normalized composite pair objective, complete-data allocations and M blocks."""
import numpy as np
from scipy.special import xlogy
from .kernel import generator_kernel
from .settings import RawPairSettings


def symmetric_matrix(vector):
    return np.array([[vector[0],vector[1]],[vector[1],vector[2]]])


def upper_vector(matrix): return np.asarray(matrix)[[0,0,1],[0,1,1]]


class PairProblem:
    def __init__(self, G, H, lags, settings=None):
        self.settings = (settings or RawPairSettings()).validate()
        G, H, lags = np.asarray(G,float), np.asarray(H,float), np.asarray(lags,float)
        if G.shape != (2,2) or H.shape != (2,2,2) or lags.shape != (2,) or not np.all(np.isfinite(G)) or not np.all(np.isfinite(H)):
            raise ValueError('Finite two-state Gram and two cross-pair tables required')
        if np.any(G < 0) or np.any(H < 0) or not np.allclose(G,G.T,atol=1e-12,rtol=1e-12):
            raise ValueError('Nonnegative pairs and symmetric Gram required')
        if not np.all(np.isfinite(lags)) or np.any(lags <= 0) or lags[1] <= lags[0]:
            raise ValueError('Positive increasing lags required')
        self.raw_G = G; self.raw_H = H; self.lags = lags
        self.scale = float(max(upper_vector(G).sum()+H.sum(),1.))
        self.G = G/self.scale; self.H = H/self.scale; self.g = upper_vector(self.G)
        self.weights = np.array([1.,1. if self.settings.gram_weighting=='upper_once' else 2.,1.])
        self.joint = self.settings.gram_model == 'joint'
        self.fixed_K = self.G.copy()
        s = self.settings
        self.lower_A = np.array([-s.maximum_contrast, np.log(s.minimum_switch), np.log(s.minimum_switch)])
        self.upper_A = np.array([s.maximum_contrast, np.log(s.maximum_switch), np.log(s.maximum_switch)])
        self.lower = np.r_[self.lower_A, np.full(4,-s.maximum_log_exposure),
                            np.full(3,np.log(s.minimum_pair_mean)) if self.joint else []]
        self.upper = np.r_[self.upper_A, np.full(4,s.maximum_log_exposure),
                            np.full(3,np.log(s.maximum_pair_mean)) if self.joint else []]

    def unpack(self, x):
        x = np.asarray(x,float)
        return x[:3], np.exp(x[3:7]).reshape(2,2), symmetric_matrix(np.exp(x[7:10])) if self.joint else self.fixed_K

    def pack(self, p, D, K):
        return np.r_[p,np.log(D).ravel(),np.log(upper_vector(K)) if self.joint else []]

    def initialize(self, start):
        delta,b,c = start; p = np.array([delta,np.log(b),np.log(c)])
        if self.joint:
            k = self.g+self.settings.initial_pair_smoothing/self.scale
            if self.settings.initial_gram=='uniform_mass': k = np.full(3,float(k.mean()))
            k = np.clip(k,self.settings.minimum_pair_mean,self.settings.maximum_pair_mean)
            K = symmetric_matrix(k)
        else: K = self.fixed_K
        B,_ = generator_kernel(p,self.lags)
        D = self.H.sum(axis=2)/(B@K).sum(axis=2)
        D = np.clip(D,np.exp(-self.settings.maximum_log_exposure),np.exp(self.settings.maximum_log_exposure))
        return self.pack(p,D,K)

    def value_gradient(self, x):
        p,D,K = self.unpack(x); B,jac = generator_kernel(p,self.lags)
        mu = D[:,:,None]*(B@K)
        if np.any(mu <= 0): raise ValueError('Positive modeled cross-pair means required')
        value = float(np.sum(self.weights*(xlogy(self.g,upper_vector(K))-upper_vector(K)))+
                      np.sum(xlogy(self.H,mu)-mu))
        score = self.H/mu-1
        grad_A = np.array([np.sum(score*D[:,:,None]*(jac[:,j]@K)) for j in range(3)])
        grad_D = (self.H-mu).sum(axis=2).ravel()
        if self.joint:
            grad_K = np.sum(np.transpose(B,(0,2,1))@(D[:,:,None]*score),axis=0)
            grad_k = np.array([grad_K[0,0],grad_K[0,1]+grad_K[1,0],grad_K[1,1]])
            grad_k += self.weights*(self.g/upper_vector(K)-1)
            gradient = np.r_[grad_A,grad_D,grad_k*upper_vector(K)]
        else: gradient = np.r_[grad_A,grad_D]
        return -value,-gradient

    def allocations(self, x):
        p,_,K = self.unpack(x); B,_ = generator_kernel(p,self.lags)
        return self.H[:,:,None,:]*B[:,:,:,None]*K[None,None,:,:]/(B@K)[:,:,None,:]

    def conditional_K_D(self, x, z):
        p,D,K = self.unpack(x); B,_ = generator_kernel(p,self.lags); hits = 0
        if self.joint:
            counts = np.array([z[:,:,0,0].sum(),z[:,:,0,1].sum()+z[:,:,1,0].sum(),z[:,:,1,1].sum()])
            exposures = np.array([(D*B[:,:,0]).sum(),(D*B.sum(axis=2)).sum(),(D*B[:,:,1]).sum()])
            raw = (self.weights*self.g+counts)/(self.weights+exposures)
            bounded = np.clip(raw,self.settings.minimum_pair_mean,self.settings.maximum_pair_mean)
            hits += int(np.sum(raw!=bounded)); K = symmetric_matrix(bounded)
        raw_D = self.H.sum(axis=2)/(B@K).sum(axis=2)
        bounded_D = np.clip(raw_D,np.exp(-self.settings.maximum_log_exposure),np.exp(self.settings.maximum_log_exposure))
        hits += int(np.sum(raw_D!=bounded_D))
        return self.pack(p,bounded_D,K),hits

    def A_complete_value_gradient(self, p, z, D, K):
        B,jac = generator_kernel(p,self.lags)
        allocated = z.sum(axis=3)
        exposure = D[:,:,None]*K.sum(axis=1)[None,None,:]
        value = float(np.sum(exposure*B-xlogy(allocated,B)))
        gradient = np.array([np.sum((exposure-allocated/B)*jac[:,j]) for j in range(3)])
        return value,gradient
