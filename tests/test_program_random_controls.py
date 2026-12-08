from copy import deepcopy
import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
from emfm.evaluation.count_supported_programs.fitting import matched_count_random_seed,identity_seed,prepare_count_programs
from emfm.evaluation.count_supported_programs.inputs import source_reference
from emfm.models.program_profile import matched_random_partition
from emfm.evaluation.program_random_controls.plan import control_grid,random_control_plan,checked_metrics,collect_points
from emfm.evaluation.program_random_controls.plots import plot_controls


def plans():
    return [json.loads(Path(p).read_text()) for p in ['configs/deconvolution-count-supported-programs-v1.json',
        'configs/deconvolution-program-capacity-v1.json','configs/deconvolution-random-program-controls-v1.json']]


def toy_reference(settings):
    rows=[]
    for dataset,units in settings['expected_units'].items():
        for groups in settings['program_counts']:
            for method in ['learned','random']:
                good=(5 if groups==8 else 4) if dataset=='cellbench' and groups in [8,16] else units
                rows.append({'dataset':dataset,'M':groups,'method':method,'units':units,'qualified_units':good,
                    'RMSE':(.02 if method=='learned' else .03)+groups*.0001 if good==units else None})
    return rows


def toy_summary(dataset,groups,reference):
    rows=[];names=['kang','baron'] if dataset=='kang-baron' else [dataset]
    for r in reference:
        if r['dataset'] not in names or r['M']!=groups:continue
        bio=r['dataset'] in ['kang','baron'];prefix='shared_count_M' if r['method']=='learned' else 'shared_count_random_M'
        rows.append({'dataset':r['dataset'],'method':prefix+str(groups),'cases' if bio else 'folds':r['units'],
            'certified_cases' if bio else 'certified_folds':r['qualified_units'],'RMSE_all_cases' if bio else 'RMSE_all_folds':r['RMSE']})
    return {'metrics':rows}


def toy_records(settings,reference):
    result=[]
    for case in control_grid(settings):
        dataset,groups,seed=case['dataset'],case['M'],case['random_seed']
        points=checked_metrics(toy_summary(dataset,groups,reference),dataset,groups,seed,settings,reference)
        result.append({**case,'anchor':False,'points':points,'all_learned_metrics_replayed':True})
    return result


class RandomProgramControlTests(unittest.TestCase):
    def test_default_seed_and_optional_same_seed_exact(self):
        base,_,_=plans();labels=np.repeat([0,1,2],[6,4,2]);identity='tiny|source'
        original=identity_seed(base,identity+'|count-random')
        self.assertEqual(matched_count_random_seed(base,identity),original)
        self.assertEqual(matched_count_random_seed({**base,'count_random_seed_override':base['seed']},identity),original)
        np.testing.assert_array_equal(matched_random_partition(labels,seed=original),
            matched_random_partition(labels,seed=matched_count_random_seed(base,identity)))
        for value in [True,-1,1.5,'1',2**63]:
            with self.assertRaises(ValueError):matched_count_random_seed({**base,'count_random_seed_override':value},identity)

    def test_all_seed_partitions_match_sizes_and_m1_is_trivial(self):
        base,_,settings=plans();labels=np.repeat([0,1,2],[6,4,2]);seen=[]
        for seed in settings['additional_random_seeds']:
            p={**base,'count_random_seed_override':seed};s=matched_count_random_seed(p,'tiny|source')
            q=matched_random_partition(labels,seed=s);np.testing.assert_array_equal(np.bincount(q),np.bincount(labels));seen.append(tuple(q))
            np.testing.assert_array_equal(matched_random_partition(np.zeros(12,int),seed=s),np.zeros(12,int))
        self.assertGreater(len(set(seen)),1)

    def test_grid_and_only_random_option_changes(self):
        base,capacity,settings=plans();before=deepcopy(base);grid=control_grid(settings)
        self.assertEqual(len(grid),75);self.assertEqual(len({tuple(r.values()) for r in grid}),75)
        anchor=random_control_plan(base,capacity,settings,4,None,anchor=True)
        derived=random_control_plan(base,capacity,settings,4,settings['additional_random_seeds'][0])
        for key in ['seed','parents','fit_settings','count_program_fit','count_program_prior','biological_reference_pseudocount','native_datasets']:
            self.assertEqual(anchor[key],derived[key]);self.assertEqual(anchor[key],base[key])
        self.assertNotIn('count_random_seed_override',anchor);self.assertIn('count_random_seed_override',derived);self.assertEqual(base,before)
        with self.assertRaises(ValueError):random_control_plan(base,capacity,settings,4,base['seed'])
        with self.assertRaises(ValueError):random_control_plan(base,capacity,settings,4,1,anchor=True)

    def test_actual_source_learning_unchanged(self):
        base,capacity,settings=plans();a=np.vstack([np.tile([90,7,3],(6,1)),np.tile([3,7,90],(6,1))]).astype(float)
        source=[a,a[:,::-1]+2];reference,_=source_reference(source,[.5,.5]);answers=[]
        for seed in [None,settings['additional_random_seeds'][0]]:
            p=random_control_plan(base,capacity,settings,2,seed,anchor=seed is None)
            parts,audit,fit=prepare_count_programs(reference,source,p,'tiny|source')
            self.assertTrue(fit['converged']);answers.append((parts,fit))
        for key in ['count','type','common']:
            if key in answers[0][0]:np.testing.assert_array_equal(answers[0][0][key],answers[1][0][key])
        for x,y in zip(answers[0][1]['profiles'],answers[1][1]['profiles']):np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(answers[0][1]['responsibilities'],answers[1][1]['responsibilities'])
        np.testing.assert_array_equal(np.bincount(answers[0][0]['count_random']),np.bincount(answers[1][0]['count_random']))
        np.testing.assert_array_equal(a,source[0])

    def test_original_learned_and_random_anchor_metric_replay(self):
        _,_,settings=plans();reference=toy_reference(settings)
        for dataset in ['kang-baron','cellbench','gse220605']:
            for groups in settings['program_counts']:
                summary=toy_summary(dataset,groups,reference)
                points=checked_metrics(summary,dataset,groups,None,settings,reference,anchor=True)
                self.assertTrue(all(r['original_metric_replay_passed'] for r in points))
                learned=next(r for r in summary['metrics'] if 'random' not in r['method'])
                if learned.get('RMSE_all_cases',learned.get('RMSE_all_folds')) is not None:
                    key='RMSE_all_cases' if dataset=='kang-baron' else 'RMSE_all_folds';learned[key]+=.01
                    with self.assertRaises(ValueError):checked_metrics(summary,dataset,groups,settings['additional_random_seeds'][0],settings,reference)

    def test_original_failed_units_not_replaced_by_success_subset(self):
        _,_,settings=plans();reference=toy_reference(settings);summary=toy_summary('cellbench',8,reference)
        points=checked_metrics(summary,'cellbench',8,settings['additional_random_seeds'][0],settings,reference)
        self.assertTrue(all(r['RMSE'] is None for r in points))
        summary['metrics'][1]['RMSE_all_folds']=.01
        with self.assertRaises(ValueError):checked_metrics(summary,'cellbench',8,settings['additional_random_seeds'][0],settings,reference)
        with self.assertRaises(ValueError):checked_metrics({'metrics':summary['metrics'][:1]},'cellbench',8,settings['additional_random_seeds'][0],settings,reference)

    def test_complete100_grid_and_null_seed_ranges(self):
        _,_,settings=plans();reference=toy_reference(settings);records=toy_records(settings,reference)
        points,ranges=collect_points(records,settings,reference);self.assertEqual(len(points),100);self.assertEqual(len(ranges),20)
        random=next(r for record in records for r in record['points'] if r['method']=='random' and r['dataset']=='kang' and r['M']==4)
        random.update(qualified_units=15,RMSE=None)
        _,ranges=collect_points(records,settings,reference)
        r=next(r for r in ranges if r['dataset']=='kang' and r['M']==4)
        self.assertEqual(r['complete_seed_scores'],4);self.assertIsNone(r['min_median_max_if_all_complete']);self.assertFalse(r['successful_subset_range_produced'])
        for bad in [records[:-1],records+[records[0]]]:
            with self.assertRaises(ValueError):collect_points(bad,settings,reference)
        random['RMSE']=.01
        with self.assertRaises(ValueError):collect_points(records,settings,reference)

    def test_no_false_learned_replay_flag(self):
        _,_,settings=plans();reference=toy_reference(settings);records=toy_records(settings,reference)
        learned=next(r for r in records[0]['points'] if r['method']=='learned');learned['RMSE']+=.01
        with self.assertRaises(ValueError):collect_points(records,settings,reference)

    def test_tiny_full_grid_plot_padding(self):
        import fitz
        _,_,settings=plans();reference=toy_reference(settings);points,_=collect_points(toy_records(settings,reference),settings,reference)
        with tempfile.TemporaryDirectory() as temp:
            plot_controls(points,reference,settings,temp)
            for dataset in settings['expected_units']:
                p=Path(temp)/('random-controls-'+dataset+'.pdf')
                with fitz.open(p) as doc:
                    self.assertEqual(len(doc),1);page=doc[0]
                    for block in page.get_text('dict')['blocks']:
                        for line in block.get('lines',[]):
                            for span in line['spans']:
                                x0,y0,x1,y1=span['bbox'];self.assertGreaterEqual(min(x0,y0),0);self.assertLessEqual(x1,page.rect.width);self.assertLessEqual(y1,page.rect.height)

    def test_cli_guards_before_real_io(self):
        env={k:v for k,v in os.environ.items() if k not in ['SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT']}
        for script in ['run.py','collect.py']:
            cmd=[sys.executable,'scripts/program_random_controls/'+script]
            for key in ['layout','layout-sha256','storage-root','run-id','expected-source']:cmd+=['--'+key,'x']
            p=subprocess.run(cmd,capture_output=True,text=True,env=env);self.assertNotEqual(p.returncode,0);self.assertIn('require Slurm',p.stderr);self.assertNotIn('FileNotFoundError',p.stderr)


if __name__=='__main__':unittest.main()
