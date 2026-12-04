import copy
import json
from pathlib import Path
import unittest
import numpy as np
from emfm.data.independent_mixture import cell_number_truth,independent_sample_axes
from emfm.models.calibration_budget import calibration_prefix,calibration_composition_prefix,allocation_predictions
from test_independent_truth import synthetic_table


class BudgetTests(unittest.TestCase):
    def fixture(self):
        samples=[c+'_'+str(i) for c in ('Jurkat','Thp1','BT474','MCF7','T47D','hMSC') for i in (1,2,3)]
        samples+=['Mix'+str(m)+'_'+r for m in range(1,7) for r in 'abc']
        axes=independent_sample_axes(samples,cell_number_truth(synthetic_table()))
        plan=json.loads((Path(__file__).resolve().parents[1]/'configs/independent-cellmix-v1.json').read_text())
        plan.update(ridge_alphas=[.1,10],rbf_bandwidths=[1.])
        return np.asarray(samples),axes,plan

    def test_nested_composition_coverage_only_uses_training_metadata(self):
        ids,axes,_=self.fixture();fold=axes['folds']['M1'];rows=fold['training_mixture'];groups=axes['groups']
        full=calibration_prefix(rows,groups,ids,15,0)
        for n in (1,3,5,15):
            selected=calibration_prefix(rows,groups,ids,n,0);np.testing.assert_array_equal(selected,full[:n])
            self.assertFalse(set(selected)&set(fold['evaluation']));self.assertEqual(len(np.unique(groups[selected])),min(n,5))
        changed=ids.copy();changed[fold['evaluation']]=['new-a','new-b','new-c']
        np.testing.assert_array_equal(full,calibration_prefix(rows[::-1],groups,changed,15,0))
        for n in (0,16,True):
            with self.assertRaises(ValueError):calibration_prefix(rows,groups,ids,n,0)

    def test_single_positive_control_identifies_ideal_yields_and_query_labels_never_fit(self):
        ids,axes,plan=self.fixture();labels=axes['labels'];groups=axes['groups'];fold=axes['folds']['M1']
        q=labels*np.arange(1,7);q/=q.sum(axis=1,keepdims=True)
        rng=np.random.default_rng(8);x=labels@rng.normal(size=(6,10))
        spaces={'native-cell':x[:,:8],'native-full':x,'native-dataset':x[:,8:],'raw-all-original':np.log1p(labels*10000)}
        for n in (1,3,5,15):
            selected=calibration_prefix(fold['training_mixture'],groups,ids,n,0)
            predictions,gain,selections,models=allocation_predictions(q,spaces,labels,fold,groups,selected,plan)
            np.testing.assert_allclose(predictions['count-calibrated'],labels[fold['evaluation']],atol=1e-14)
            self.assertEqual(len(selections['native-full']['final_rows']),18+n)
            changed=labels.copy();changed[fold['evaluation']]=1/6
            after,after_gain,after_selection,after_models=allocation_predictions(q,spaces,changed,fold,groups,selected,plan)
            for name in predictions:np.testing.assert_array_equal(predictions[name],after[name])
            for name,model in models.items():
                for key in model:np.testing.assert_array_equal(model[key],after_models[name][key])
            self.assertEqual(selections,after_selection)
            for key in gain:np.testing.assert_array_equal(gain[key],after_gain[key])

    def test_composition_budget_keeps_all_repeats_and_distinguishes_three_library_designs(self):
        ids,axes,_=self.fixture();fold=axes['folds']['M1'];rows=fold['training_mixture'];groups=axes['groups']
        one=calibration_composition_prefix(rows,groups,ids,1,0)
        three_libraries=calibration_prefix(rows,groups,ids,3,0)
        self.assertEqual(len(one),3);self.assertEqual(len(np.unique(groups[one])),1)
        self.assertEqual(len(three_libraries),3);self.assertEqual(len(np.unique(groups[three_libraries])),3)
        previous=set()
        changed=ids.copy();changed[fold['evaluation']]=['new-a','new-b','new-c']
        for n in (1,2,3,5):
            chosen=calibration_composition_prefix(rows,groups,ids,n,0)
            self.assertEqual(len(chosen),3*n);self.assertEqual(len(np.unique(groups[chosen])),n)
            self.assertTrue(previous<=set(chosen));previous=set(chosen)
            np.testing.assert_array_equal(chosen,calibration_composition_prefix(rows[::-1],groups,changed,n,0))
            for group in np.unique(groups[chosen]):self.assertEqual(set(chosen[groups[chosen]==group]),set(rows[groups[rows]==group]))
        self.assertEqual(set(chosen),set(rows))
        for n in (0,6,True):
            with self.assertRaises(ValueError):calibration_composition_prefix(rows,groups,ids,n,0)
