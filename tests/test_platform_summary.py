import copy
from itertools import product
import math
import unittest

from emfm.evaluation.platform_summary import FAMILY_MODELS,PLATFORMS,AMOUNTS,QUERY_WELLS,summarize_platform_scores


def tiny_scores():
    rows=[]
    for family,models in FAMILY_MODELS.items():
        for model,seed,amount,r,c,q in product(models,range(5),AMOUNTS,PLATFORMS,PLATFORMS,PLATFORMS):
            mse=.01+.001*AMOUNTS.index(amount)+.0001*seed+.0002*(q=='sortseq')
            if not model.endswith('-raw'):mse+=.003*(c!=q)
            mse+=.02*(r!=q)+.01*(family!='classical')
            rows.append({'family':family,'model':model,'seed':seed,'held_amount_pg':amount,'reference_platform':r,
                'calibration_platform':c,'query_platform':q,'reference_matched':r==q,'calibration_matched':c==q,
                'query_wells':QUERY_WELLS[AMOUNTS.index(amount)],'nominal_fraction_macro_mse':mse,
                'nominal_fraction_macro_rmse':math.sqrt(mse)})
    return rows


class PlatformSummaryTests(unittest.TestCase):
    def test_complete_grid_equal_fold_sqrt_mse_ranges_and_paired_points(self):
        rows=tiny_scores();result=summarize_platform_scores(rows)
        self.assertEqual(result['scalar_rows'],2880);self.assertEqual(len(result['by_condition']),72)
        self.assertEqual(len(result['by_direction']),144)
        selected=next(r for r in result['by_condition'] if r['family']=='classical' and r['model']=='count-em-calibrated'
            and r['reference_matched'] and r['calibration_matched'])
        self.assertAlmostEqual(selected['macro_rmse'],math.sqrt(.01+.0015+.0002+.0001),places=13)
        self.assertEqual(selected['folds'],40)
        self.assertAlmostEqual(selected['allocation_rmse'][0],math.sqrt(.0116),places=13)
        self.assertEqual(selected['allocation_range'],[selected['allocation_rmse'][0],selected['allocation_rmse'][-1]])
        self.assertTrue(all(r['em_lower_mse_folds']==40 for r in result['paired_primary_comparisons']))
        self.assertNotAlmostEqual(selected['macro_rmse'],sum(math.sqrt(.01+.001*i+.0001*s+.0002*q)
            for i,s,q in product(range(4),range(5),range(2)))/40,places=8)

    def test_missing_duplicate_nonfinite_wrong_axis_count_flag_and_raw_invariance_refused(self):
        for fault in ('missing','duplicate','nan','rmse','axis','count','flag','raw-calibration'):
            rows=tiny_scores()
            if fault=='missing':rows.pop()
            elif fault=='duplicate':rows.append(rows[0].copy())
            elif fault=='nan':rows[0]['nominal_fraction_macro_mse']=float('nan')
            elif fault=='rmse':rows[0]['nominal_fraction_macro_rmse']=.5
            elif fault=='axis':rows[0]['seed']=9
            elif fault=='count':rows[0]['query_wells']+=1
            elif fault=='flag':rows[0]['reference_matched']=not rows[0]['reference_matched']
            else:
                row=next(r for r in rows if r['model']=='count-em-raw')
                row['nominal_fraction_macro_mse']+=.001;row['nominal_fraction_macro_rmse']=math.sqrt(row['nominal_fraction_macro_mse'])
            with self.assertRaises(ValueError):summarize_platform_scores(rows)


if __name__=='__main__':unittest.main()
