"""Small algebraic fixtures for the template-index manuscript reparameterization."""
import unittest

import numpy as np
from scipy.special import logsumexp

from emfm.models.count_supported_programs import ConditionalPrograms
from emfm.models.program_profile import ProgramProfile
from emfm.evaluation.count_supported_programs.inputs import source_reference


class TemplateFormulationTests(unittest.TestCase):
    def setUp(self):
        self.blocks = [np.array([[8., 2.], [4., 1.], [1., 8.], [2., 9.], [0., 0.], [0., 0.]]),
                       np.array([[2., 3., 5.], [1., 2., 4.], [9., 3., 1.], [8., 4., 2.], [3., 2., 5.], [0., 0., 0.]])]
        self.x = np.column_stack(self.blocks); self.kind = np.array([0, 0, 1, 1, 1])
        self.pi = [np.array([[.75, .25], [.20, .80]]),
                   np.array([[.2, .3, .5], [.6, .3, .1]])]
        self.omega = np.array([.4, .6]); self.tau = 1.3; self.eta = .7
        self.model = ConditionalPrograms(self.blocks, 2, profile_prior=self.tau, weight_prior=self.eta)

    def test_flat_template_likelihood_prior_and_responsibilities_equal_actual_model(self):
        pi = np.column_stack(self.pi); exposure = self.x.sum(0)
        baseline = exposure.copy()
        for kind in range(2): baseline[self.kind==kind] /= exposure[self.kind==kind].sum()
        score = self.x@np.log(pi).T
        normalizer = logsumexp(score+np.log(self.omega), axis=1)
        prior = self.tau*np.sum(baseline[None, :]*np.log(pi)) + self.eta/2*np.log(self.omega).sum()
        actual = self.model.evaluate(self.pi, self.omega)
        self.assertAlmostEqual(actual['objective_per_source_RNA'], -(normalizer.sum()+prior)/self.x.sum(), places=13)
        np.testing.assert_allclose(actual['responsibilities'], np.exp(score+np.log(self.omega)-normalizer[:, None]))
        np.testing.assert_allclose(actual['responsibilities'][-1], self.omega)
        for kind in range(2): np.testing.assert_allclose(pi[:, self.kind==kind].sum(1), 1.)
        np.testing.assert_allclose(pi.sum(1), 2.)

    def test_flat_mstep_with_type_block_denominator_equals_actual_updates(self):
        r = self.model.evaluate(self.pi, self.omega)['responsibilities']
        profiles, omega = self.model.m_step(r)
        totals = np.column_stack([x.sum(1) for x in self.blocks]); baseline = np.concatenate(self.model.baselines)
        flat = (r.T@self.x+self.tau*baseline[None, :])/(r.T@totals[:, self.kind]+self.tau)
        np.testing.assert_allclose(flat, np.column_stack(profiles), atol=1e-14)
        np.testing.assert_allclose(omega, (r.sum(0)+self.eta/2)/(len(r)+self.eta))

    def test_count_weighted_KL_identity_handles_zero_type_and_zero_gene_totals(self):
        score = self.x@np.log(np.column_stack(self.pi)).T
        reconstruction = np.zeros_like(score)
        for x, pi in zip(self.blocks, self.pi):
            totals = x.sum(1)
            for g, total in enumerate(totals):
                if total == 0: continue
                observed = x[g]/total; positive = observed>0
                constant = np.sum(x[g, positive]*np.log(observed[positive]))
                for m in range(2):
                    divergence = np.sum(observed[positive]*np.log(observed[positive]/pi[m, positive]))
                    reconstruction[g, m] += constant-total*divergence
        np.testing.assert_allclose(score, reconstruction, atol=1e-13)

    def query(self):
        phi = self.x+.5; phi /= phi.sum(0)
        groups = np.array([0, 0, 1, 1, 2, 2]); y = np.array([10., 6., 4., 2., 0., 0.])
        u = np.array([.10, .20, .15, .25, .30])
        return phi, groups, y, u

    def test_direct_query_conditioning_equals_profiled_objective_and_RNA_recovery(self):
        phi, groups, y, u = self.query(); actual = ProgramProfile(y, phi, groups).evaluate(u)
        mu = phi@u; mass = np.bincount(groups, weights=mu); observed = np.bincount(groups, weights=y)
        conditional_nll = -np.sum(y*np.log(mu/mass[groups]))
        self.assertAlmostEqual(actual['objective'], conditional_nll/y.sum(), places=13)
        amplitude = observed/y.sum()/mass
        np.testing.assert_allclose(actual['group_amplitudes'], amplitude)
        self.assertEqual(amplitude[2], 0.)
        contribution = u*np.sum(amplitude[groups, None]*phi, axis=0)
        np.testing.assert_allclose(actual['post_response_weights'], contribution)
        self.assertAlmostEqual(contribution.sum(), 1., places=13)
        shares = np.bincount(self.kind, weights=contribution)
        self.assertAlmostEqual(shares.sum(), 1., places=13)
        f = observed/y.sum(); positive = f>0
        self.assertAlmostEqual(actual['full_profiled_NLL'], conditional_nll/y.sum()-f[positive]@np.log(f[positive]), places=13)

    def test_conditional_objective_gradient_matches_simplex_finite_difference(self):
        phi, groups, y, u = self.query(); model = ProgramProfile(y, phi, groups); actual = model.evaluate(u)
        def objective(w):
            mu = phi@w; h = np.bincount(groups, weights=mu)
            return -np.sum(y/y.sum()*np.log(mu/h[groups]))
        eps = 1e-6
        for c in range(len(u)-1):
            direction = np.eye(len(u))[c]-np.eye(len(u))[-1]
            difference = (objective(u+eps*direction)-objective(u-eps*direction))/(2*eps)
            self.assertAlmostEqual(difference, actual['gradient']@direction, places=8)

    def test_unequal_source_width_aliases_preserve_flat_template_model(self):
        source = [self.blocks[0], self.blocks[1][:, :1]]
        padded, _ = source_reference(source, [.5, .5]); mapping = np.array([0, 1, 2, 2])
        flat = np.column_stack([padded[:, 0, :], padded[:, 1, :1]])
        internal = np.array([.1, .2, .3, .4]); collapsed = np.bincount(mapping, weights=internal)
        groups = np.array([0, 0, 1, 1, 2, 2]); y = np.array([8., 3., 2., 9., 0., 0.])
        old = ProgramProfile(y, padded, groups).evaluate(internal)
        new = ProgramProfile(y, flat, groups).evaluate(collapsed)
        self.assertAlmostEqual(old['objective'], new['objective'], places=13)
        np.testing.assert_allclose(old['probability'], new['probability'])
        shares = np.array([new['post_response_weights'][:2].sum(), new['post_response_weights'][2]])
        np.testing.assert_allclose(old['type_RNA_weights'], shares)


if __name__ == '__main__': unittest.main()
