import unittest
import numpy as np
from scipy.optimize import linprog, minimize
from emfm.models.program_budget import ProgramBudget, bounded_multinomial, fit_budget
from emfm.models.programwise_rna import ProgramwiseRNA, fit_programwise
from emfm.models.program_budget.readout import physical_readout, allocation_profiles


class ProgramBudgetTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(417)
        self.r = rng.uniform(.05, 1, (18, 2, 2))
        self.r /= self.r.sum(axis=0)
        self.groups = np.repeat(np.arange(3), 6)
        self.y = np.arange(1, 19)*7

    def test_source_nesting_and_oracle(self):
        rng = np.random.default_rng(91)
        for expansion in (0., .2, 1.):
            m = ProgramBudget(self.y, self.r, self.groups, expansion=expansion)
            joint = rng.dirichlet(np.ones(4)).reshape(2, 2)
            v = m.source_mass*joint[None]
            m.validate(v)
            _, _, p = m.evaluate(v)
            np.testing.assert_allclose(p, self.r.reshape(18, 4)@joint.ravel(), atol=1e-14)
            for _ in range(10):
                gradient = rng.normal(size=m.size)
                answer = m.linear_oracle(gradient)
                m.validate(answer)
                lp = linprog(gradient, A_eq=np.ones((1, m.size)), b_eq=[1], A_ub=-m.constraints,
                             b_ub=np.zeros(len(m.constraints)), bounds=(0., None), method='highs')
                self.assertTrue(lp.success)
                self.assertAlmostEqual(gradient@answer, lp.fun, places=10)

    def test_gradient_and_m_step(self):
        m = ProgramBudget(self.y, self.r, self.groups)
        v = m.initial.ravel()
        _, gradient, _ = m.evaluate(v)
        for j in range(m.size):
            d = np.eye(m.size)[j]*1e-7
            numerical = (m.evaluate(v+d)[0]-m.evaluate(v-d)[0])/2e-7
            self.assertAlmostEqual(gradient[j], numerical, places=7)
        for _ in range(15):
            candidate = m.em_map(v)
            m.validate(candidate)
            self.assertLessEqual(m.evaluate(candidate)[0], m.evaluate(v)[0]+1e-12)
            v = candidate
        for a in (np.array([1., 2., 7.]), np.array([0., 0., 2.]), np.zeros(3)):
            lo, hi = np.array([.1, .1, .2]), np.array([.3, .7, .6])
            b = bounded_multinomial(a, lo, hi)
            result = minimize(lambda x: -float(a@np.log(x)), [1/3]*3, method='SLSQP',
                              bounds=list(zip(lo, hi)), constraints={'type': 'eq', 'fun': lambda x: x.sum()-1},
                              options={'ftol': 1e-12, 'maxiter': 500})
            self.assertTrue(result.success)
            self.assertLessEqual(-a@np.log(b), result.fun+1e-9)

    def test_no_budget_limit_and_same_objective_em(self):
        m = ProgramBudget(self.y, self.r, self.groups, expansion=1.)
        direct = fit_budget(m, max_iterations=1500)
        old = fit_programwise(ProgramwiseRNA(self.y, self.r, self.groups))
        self.assertTrue(direct['converged'])
        self.assertAlmostEqual(direct['negative_log_score_per_read'], old['negative_log_score_per_read'], places=6)
        constrained = ProgramBudget(self.y, self.r, self.groups)
        d = fit_budget(constrained, max_iterations=2000)
        e = fit_budget(constrained, solver='em', max_iterations=20000)
        self.assertTrue(d['converged'])
        self.assertTrue(e['converged'])
        self.assertLess(abs(d['negative_log_score_per_read']-e['negative_log_score_per_read']), 1e-6)
        self.assertTrue(all(b['negative_log_score_per_read'] <= a['negative_log_score_per_read']+1e-11
                            for a, b in zip(e['history'], e['history'][1:])))

    def test_input_and_infeasible_budget_rejection(self):
        with self.assertRaises(ValueError): ProgramBudget(self.y+.1, self.r, self.groups)
        m = ProgramBudget(self.y+.1, self.r, self.groups, allow_fractional_counts=True)
        v = np.zeros(m.shape); v[0, 0, 0] = 1.
        with self.assertRaises(ValueError): m.validate(v)
        for expansion in (-.1, 1.1, float('nan')):
            with self.assertRaises(ValueError): ProgramBudget(self.y, self.r, self.groups, expansion=expansion)

    def test_full_support_witness_and_unique_boundary(self):
        p = np.array([[.8, .5, .5, .5], [.1, .4, .1, .25], [.1, .1, .4, .25]])
        h = np.array([[1., 1., 0., 0.], [0., 0., 1., 1.]])
        ambiguous = physical_readout(p, np.array([0., 0., 0., 1.]), np.array([50., 25., 25.]), h)
        self.assertGreater(ambiguous['maximum_accepted_witness_difference'], .4)
        self.assertFalse(ambiguous['converged'])
        unique = physical_readout(p, np.array([1., 0., 0., 0.]), np.array([80., 10., 10.]), h)
        self.assertTrue(unique['converged'])
        self.assertLess(unique['maximum_accepted_witness_difference'], 1e-8)
        for result in (ambiguous, unique):
            for record in result['types']:
                for direction in record['directions']:
                    witness = direction['witness']
                    self.assertTrue(witness['accepted'])
                    self.assertLess(witness['score_difference'], 1e-8)

    def test_budget_readout_and_masked_profile_reconstruction(self):
        m = ProgramBudget(self.y, self.r, self.groups)
        v = m.initial.ravel()
        p = allocation_profiles(m)
        np.testing.assert_allclose(p@v, m.evaluate(v)[2])
        h = np.tile(np.repeat(np.eye(m.types), m.templates, axis=1), (1, len(m.blocks)))
        result = physical_readout(p, v, self.y, h, inequalities=m.constraints)
        self.assertTrue(result['converged'])
        self.assertLess(result['maximum_accepted_witness_difference'], 1e-8)


if __name__ == '__main__':
    unittest.main()
