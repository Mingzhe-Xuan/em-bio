import copy
import json
from pathlib import Path
import unittest

import numpy as np

from emfm.adapters.published_dose import published_dose_weights, require_panobinostat_task, validate_dose_prior_spec
from emfm.models.state_dose_training import dose_covariates


class PublishedDoseTests(unittest.TestCase):
    def setUp(self):
        self.profile=json.loads((Path(__file__).resolve().parents[1]/'configs/panobinostat-published-prior.json').read_text())
        self.spec=self.profile['feature_spec']

    def test_native_concentration_nodes_are_exact_convex_basis_and_clipping_is_explicit(self):
        np.testing.assert_array_equal(published_dose_weights([0,50,500,5000],self.spec),np.eye(4))
        weights=published_dose_weights([10,100,1000,10000],self.spec)
        self.assertTrue(np.all(weights>=0));np.testing.assert_allclose(weights.sum(1),1)
        np.testing.assert_array_equal(weights[-1], [0,0,0,1])
        self.assertGreater(weights[1,1],0);self.assertGreater(weights[1,2],0)
        np.testing.assert_array_equal(weights[1,[0,3]],[0,0])

    def test_query_values_do_not_change_training_scale_or_other_query_features(self):
        base=dose_covariates([0,10,10000],[100,1000],7,self.spec)
        other=dose_covariates([0,10,10000],[9999,100,1000],7,self.spec)
        np.testing.assert_array_equal(base,other[1:])
        np.testing.assert_array_equal(base[:,:3],dose_covariates([0,10,10000],[100,1000],3))

    def test_invalid_units_knots_dimensions_and_queries_refused(self):
        for update in [dict(dose_unit='uM'),dict(knots=[0,50,50,5000]),dict(knots=[1,50,500,5000]),
                       dict(knots=[0,np.nan,500,5000]),dict(outside_published_support='extrapolate')]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                validate_dose_prior_spec({**self.spec,**update})
        for doses in [[-1],[np.nan],[[100]], [np.inf]]:
            with self.subTest(doses=doses), self.assertRaises(ValueError):published_dose_weights(doses,self.spec)
        with self.assertRaises(ValueError):dose_covariates([0,10000],[100],7)
        with self.assertRaises(ValueError):dose_covariates([0,10000],[100],4,self.spec)

    def test_prior_task_requires_actual_source_catalog_and_physical_units(self):
        prep=dict(data_sha256='603ed16c5e25401c8a7f5bb0b2b045179701017d65dcfc6aeea71722a66cd10a')
        completed=dict(splits=[dict(drug='S1030_A549',outer_dose=100,stage=stage,catalog_number='S1030',
            dose_unit='nM',time_h=24,cell_line='A549') for stage in ['inner','outer']])
        require_panobinostat_task(prep,completed,['S1030_A549'],[100])
        for field,value in [('dose_unit','encoded'),('catalog_number','other'),('cell_line','MCF7'),('time_h',72)]:
            wrong=copy.deepcopy(completed);wrong['splits'][0][field]=value
            with self.subTest(field=field), self.assertRaises(ValueError):
                require_panobinostat_task(prep,wrong,['S1030_A549'],[100])
        with self.assertRaises(ValueError):require_panobinostat_task(prep,completed,['Dex'],[1])
