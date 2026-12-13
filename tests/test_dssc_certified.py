import copy
import json
from pathlib import Path
import unittest

from emfm.evaluation.dssc_major.certified import pcc_bound_selection
from emfm.evaluation.dssc_major.core import select_parameters


def row(c,score,a=0,b=0):
    return {'folds':5,'lambda1':a,'lambda2':b,'lambdaC':c,'PCC.C':score,'RMSE.T':10.}


class CertificateTests(unittest.TestCase):
    def setUp(self):self.plan=json.loads(Path('configs/dssc-major-v1.json').read_text())

    def test_exact_ceiling_preserves_first_tie_and_both_endpoint_grids(self):
        scores={0:.8,.1:1.,1:.9,10:1.,100:1.,1000:1.,10000:1.}
        full=[row(c,scores[c]) for c in self.plan['lambdaC_union']]+[row(1000,1.,.001,.001)]
        called=[]
        def evaluate(c):called.append(c);return row(c,scores[c])
        def forbidden():raise AssertionError('A certified ceiling cannot require a later candidate')
        rows,proof=pcc_bound_selection(evaluate,forbidden,self.plan)
        self.assertTrue(proof['certified']);self.assertEqual(called,[0,.1,1,10])
        for name in ['paper-pcc','code-pcc']:
            self.assertEqual(select_parameters(rows,name,self.plan),select_parameters(full,name,self.plan))

    def test_near_one_never_certifies_and_exact_full_fallback_is_retained(self):
        prefix=[row(c,.99999) for c in self.plan['lambdaC_union']]
        full=prefix+[row(1000,1.,.001,.001)];calls=[]
        def fallback():calls.append(True);return full
        rows,proof=pcc_bound_selection(lambda c:row(c,.99999),fallback,self.plan)
        self.assertFalse(proof['certified']);self.assertEqual(calls,[True]);self.assertEqual(rows,full)
        self.assertEqual(select_parameters(rows,'paper-pcc',self.plan)[0]['lambda1'],.001)

    def test_paper_only_search_does_not_include_code_extra_endpoint(self):
        called=[]
        def evaluate(c):called.append(c);return row(c,1. if c==1 else .5)
        rows,proof=pcc_bound_selection(evaluate,lambda:[],self.plan,('paper-pcc',))
        self.assertTrue(proof['certified']);self.assertEqual(called,[0,1])

    def test_invalid_bound_or_candidate_order_is_not_an_approximate_certificate(self):
        with self.assertRaisesRegex(ValueError,'bound'):
            pcc_bound_selection(lambda c:row(c,1.0001),lambda:[],self.plan)
        changed=copy.deepcopy(self.plan);changed['lambdaC_union']=list(reversed(changed['lambdaC_union']))
        with self.assertRaisesRegex(ValueError,'order'):
            pcc_bound_selection(lambda c:row(c,1.),lambda:[],changed)


if __name__=='__main__':unittest.main()
