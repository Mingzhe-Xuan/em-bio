import copy
import unittest
import numpy as np
from emfm.data.independent_mixture import CELL_LINE_COMPONENTS,cell_number_truth,independent_sample_axes


def synthetic_table():
    rows=[{'A1':'Cell type','B1':'Mixture','C1':'Tissue','D1':'Cell count','E1':'Flow count','F1':'Single-cell RNA count'}]
    for m in range(1,7):
        for k,c in enumerate(CELL_LINE_COMPONENTS):
            n=str(len(rows)+1);rows.append({'A'+n:c,'B'+n:'M'+str(m),'C'+n:'synthetic',
                'D'+n:str(.5 if k==m-1 else .1),'E'+n:'0.123','F'+n:'0.234'})
    return [{'name':'Composition','source_rows':rows}]


class TruthTests(unittest.TestCase):
    def test_original_cells_and_different_measurement_targets(self):
        truth=cell_number_truth(synthetic_table());self.assertEqual(truth['primary_cell_number_fractions'].shape,(6,6))
        np.testing.assert_allclose(truth['primary_cell_number_fractions'].sum(axis=1),1)
        np.testing.assert_allclose(truth['source_flow_and_scrna_fractions'][:,:,0],.123)
        for mutate in ('header','duplicate','missing','negative','sum'):
            sheet=synthetic_table();rows=sheet[0]['source_rows']
            if mutate=='header':rows[0]['D1']='Flow count'
            if mutate=='duplicate':rows[2]['A3']=rows[1]['A2']
            if mutate=='missing':rows.pop()
            if mutate=='negative':rows[1]['D2']='-0.1'
            if mutate=='sum':rows[1]['D2']='0.6'
            with self.assertRaises(ValueError):cell_number_truth(sheet)

    def test_complete_sample_axes_and_leave_whole_composition_out(self):
        samples=[c+'_'+str(i) for c in ('Jurkat','Thp1','BT474','MCF7','T47D','hMSC') for i in (1,2,3)]
        samples+=['Mix'+str(m)+'_'+r for m in range(1,7) for r in 'abc']
        truth=cell_number_truth(synthetic_table());axes=independent_sample_axes(samples,truth)
        for mixture,roles in axes['folds'].items():
            self.assertEqual(len(roles['reference']),18);self.assertEqual(len(roles['training_mixture']),15)
            self.assertEqual(len(roles['evaluation']),3)
            self.assertEqual(set(axes['groups'][roles['evaluation']]),{mixture})
            self.assertNotIn(mixture,axes['groups'][roles['training_mixture']])
            self.assertFalse(set(roles['evaluation'])&set(roles['reference']))
        for bad in (samples[:-1],samples[:-1]+[samples[0]],['THP1_1']+samples[1:]):
            with self.assertRaises(ValueError):independent_sample_axes(bad,truth)
