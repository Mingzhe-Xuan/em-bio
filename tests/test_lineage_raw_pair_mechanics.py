"""Independent six-clone algebra check, not a complete EM or rate fitter."""
from fractions import Fraction as F
import math
import unittest
import numpy as np


class RawPairMechanicsTests(unittest.TestCase):
    def test_negative_inverse_exact_allocations_and_working_K_D_blocks(self):
        early = np.array([[2,0],[2,0],[0,2],[0,2],[1,1],[1,1]])
        late1 = np.array([[1,0],[0,0],[0,1],[0,0],[1,0],[0,1]])
        late2 = np.array([[1,0],[0,0],[0,1],[0,0],[1,1],[1,1]])
        G = early.T@early-np.diag(early.sum(axis=0)); H = [late1.T@early,late2.T@early]
        np.testing.assert_array_equal(G, [[4,2],[2,4]])
        np.testing.assert_array_equal(H[0], [[3,1],[1,3]])
        self.assertLess(np.linalg.solve(G.T,H[0].T).T[0,1], 0)
        B = [[[F(5,4),F(3,4)],[F(3,4),F(5,4)]],
             [[F(17,8),F(15,8)],[F(15,8),F(17,8)]]]
        for a in range(2):
            for b in range(2):
                self.assertEqual(B[1][a][b], sum(B[0][a][u]*B[0][u][b] for u in range(2)))
        K = [[F(int(G[u,b]))+F(1,2) for b in range(2)] for u in range(2)]
        D = [[F(1),F(1)] for _ in range(2)]
        def objective(K, D):
            value = sum(float(G[u,b])*math.log(float(K[u][b]))-float(K[u][b]) for u in range(2) for b in range(u,2))
            for l in range(2):
                for a in range(2):
                    for b in range(2):
                        mean = D[l][a]*sum(B[l][a][u]*K[u][b] for u in range(2))
                        value += float(H[l][a,b])*math.log(float(mean))-float(mean)
            return value
        before = objective(K,D); z = {}
        for l in range(2):
            for a in range(2):
                for b in range(2):
                    total = sum(B[l][a][u]*K[u][b] for u in range(2))
                    for u in range(2):
                        z[l,a,u,b] = F(int(H[l][a,b]))*B[l][a][u]*K[u][b]/total
                    self.assertEqual(sum(z[l,a,u,b] for u in range(2)), int(H[l][a,b]))
        newK = [[F(0),F(0)],[F(0),F(0)]]
        for u in range(2):
            newK[u][u] = (F(int(G[u,u]))+sum(z[l,a,u,u] for l in range(2) for a in range(2)))/(1+sum(D[l][a]*B[l][a][u] for l in range(2) for a in range(2)))
        newK[0][1] = newK[1][0] = (F(int(G[0,1]))+sum(z[l,a,0,1]+z[l,a,1,0] for l in range(2) for a in range(2)))/(1+sum(D[l][a]*(B[l][a][0]+B[l][a][1]) for l in range(2) for a in range(2)))
        after_K = objective(newK,D)
        newD = [[sum(F(int(H[l][a,b])) for b in range(2))/sum(B[l][a][u]*newK[u][b] for u in range(2) for b in range(2)) for a in range(2)] for l in range(2)]
        after_D = objective(newK,newD)
        self.assertGreaterEqual(after_K,before)
        self.assertGreaterEqual(after_D,after_K)
        self.assertAlmostEqual(after_D,-1.9744352718032228,places=12)


if __name__ == '__main__': unittest.main()
