from copy import deepcopy
import json,shutil,tempfile,unittest
from pathlib import Path
from test_paired_analysis import tiny_originals
from emfm.evaluation.paired_analysis.study import run


class CompleteStatisticalProfileTests(unittest.TestCase):
    def test_optional_profile_preserves_all_existing_comparisons(self):
        old=json.loads(Path('configs/deconvolution-paired-analysis-rnasieve-v1.json').read_text())
        new=json.loads(Path('configs/deconvolution-paired-analysis-statistical-complete-v1.json').read_text())
        extra=['mead-core','epic','epic-variance'];self.assertEqual(new['comparators'],old['comparators']+extra)
        back=deepcopy(new);back['version']=old['version']
        for name in extra:
            back['comparators'].remove(name);del back['parents'][name],back['replay_RMSE'][name]
        self.assertEqual(old,back)
        self.assertEqual(new['parents']['mead-core']['job_id'],'3708')
        self.assertIsNone(new['replay_RMSE']['epic']['kang']);self.assertIsNone(new['replay_RMSE']['epic-variance']['cellbench'])

    def test_multimethod_failures_kept_and_old_effects_exact(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);bundle,index,parents,settings=tiny_originals(root)
            original=root/'original';original.mkdir();run(bundle,index,parents,settings,original)
            old=json.loads((original/'paired_effects.json').read_text())
            extra=['mead-core','epic','epic-variance']
            for name in extra:
                folder=root/name;shutil.copytree(parents['fake'],folder);parents[name]=folder
                rows=json.loads((folder/'folds.json').read_text())
                counters={}
                for r in rows:
                    dataset=r['dataset'];i=counters.get(dataset,0);counters[dataset]=i+1;r['method']=name
                    if name=='epic':r['qualified']=not ((dataset=='kang' and i<3) or (dataset=='baron' and i<1) or dataset=='gse220605')
                    if name=='epic-variance':r['qualified']=not ((dataset=='kang' and i<7) or (dataset=='cellbench' and i<2))
                (folder/'folds.json').write_text(json.dumps(rows))
                settings['replay_RMSE'][name]=deepcopy(settings['replay_RMSE']['fake'])
                settings['comparators'].append(name)
            for dataset in ['kang','baron','gse220605']:settings['replay_RMSE']['epic'][dataset]=None
            for dataset in ['kang','cellbench']:settings['replay_RMSE']['epic-variance'][dataset]=None
            output=root/'extended';output.mkdir();summary=run(bundle,index,parents,settings,output)
            self.assertEqual(summary['comparisons'],16);self.assertEqual(summary['complete_comparisons'],11);self.assertEqual(summary['failures'],5)
            effects=json.loads((output/'paired_effects.json').read_text());self.assertEqual([r for r in effects if r['comparator']=='fake'],old)
            failures=json.loads((output/'failure_summary.json').read_text())
            self.assertEqual({(r['dataset'],r['comparator']) for r in failures},{('kang','epic'),('baron','epic'),('gse220605','epic'),('kang','epic-variance'),('cellbench','epic-variance')})
            for r in failures:
                self.assertIsNone(r['delta_MSE']);self.assertIsNone(r['delta_RMSE']);self.assertFalse(r['successful_only_summary_produced'])
            for r in effects:
                if r['complete']:self.assertFalse(r['sensitivity']['nominal_confidence_interval'])


if __name__=='__main__':unittest.main()
