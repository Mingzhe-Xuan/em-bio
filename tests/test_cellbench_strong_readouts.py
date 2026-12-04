from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import shutil
import unittest
from unittest.mock import patch

import numpy as np

from emfm.data.cellbench_task import reference_validation_split
from emfm.data.download import sha256_file
from emfm.models.deconvolution_baselines import fit_rbf_path,predict_rbf
from test_cellbench_embedding import make_cache,working_directory
from test_cellbench_task import protocol


ROOT=Path(__file__).resolve().parents[1]


class StrongReadoutTests(unittest.TestCase):
    def test_centered_RBF_recovers_nonlinear_fractions_and_preserves_intercept(self):
        t=np.linspace(-2,2,17);x=np.column_stack([t,np.ones(len(t))])
        y=np.column_stack([.3+.15*np.cos(np.pi*t/2),.2+.025*t]);y=np.column_stack([y,1-y.sum(axis=1)])
        model=fit_rbf_path(x,y,[1e-8],[.3])[0]
        np.testing.assert_allclose(predict_rbf(x,model),y,atol=1e-7)
        shifted=fit_rbf_path(x*7+13,y,[1e-8],[.3])[0]
        query=np.column_stack([np.linspace(-1.9,1.9,15),np.ones(15)])
        np.testing.assert_allclose(predict_rbf(query,model),predict_rbf(query*7+13,shifted),atol=1e-10)
        constant=np.tile([.2,.3,.5],(len(t),1));model=fit_rbf_path(x,constant,[.1],[1])[0]
        np.testing.assert_allclose(predict_rbf(query,model),np.tile([.2,.3,.5],(len(query),1)),atol=1e-14)
        for penalties,widths in (([0],[1]),([1],[0]),([np.nan],[1])):
            with self.assertRaises(ValueError):fit_rbf_path(x,y,penalties,widths)

    def test_pure_validation_is_stratified_deterministic_and_excludes_queries(self):
        components=np.array([0]*8+[1]*8+[2]*8+[-1]*4);ids=np.array(['well'+str(i) for i in range(28)])
        refs=np.arange(24);train,val=reference_validation_split(refs,components,ids,.25)
        self.assertEqual(len(train),18);self.assertEqual(len(val),6)
        self.assertFalse(set(train)&set(val));self.assertEqual(set(train)|set(val),set(refs))
        self.assertTrue(all(np.sum(components[val]==k)==2 for k in range(3)))
        changed=ids.copy();changed[24:]=['query'+str(i) for i in range(4)]
        again=reference_validation_split(refs[::-1],components,changed,.25)
        np.testing.assert_array_equal(again[0],train);np.testing.assert_array_equal(again[1],val)
        with self.assertRaises(ValueError):reference_validation_split(np.r_[0:3,8:16,16:24],components,ids,.25)

    def test_full_eight_fold_selection_refits_original_labels_and_replays_models(self):
        self._run_entry(False)

    def test_fixed_native_parts_keep_joint_selection_and_do_not_choose_on_outer_scores(self):
        self._run_entry(True)

    def test_actual_native_input_control_keeps_original_outputs_and_replay_gate(self):
        self._run_entry(False,True)

    def _run_entry(self,report_parts,input_control=False):
        with tempfile.TemporaryDirectory() as d,working_directory(d):
            root=Path(d);counts_plan=protocol();data,cache,_,_=make_cache(root,counts_plan,repeats=2)
            config=json.loads((cache/'config.json').read_text());config['model_dir']='models/fixture'
            (cache/'config.json').write_text(json.dumps(config));done=json.loads((cache/'completed.json').read_text())
            done['config_sha256']=sha256_file(cache/'config.json');(cache/'completed.json').write_text(json.dumps(done))
            if input_control:
                old=root/'original';shutil.copytree(cache,old)
                with np.load(cache/'embeddings.npz',allow_pickle=False) as z:ids=z['cell_ids'];weights=np.column_stack([np.ones(len(ids)),z['embeddings']+.4])
                np.savez_compressed(cache/'native_inputs.npz',token_ids=np.tile([0,0,1,2],(len(ids),1)),weights=weights,masks=np.zeros(weights.shape,dtype=bool),cell_ids=ids,protein_rows=np.asarray(3))
                config['save_native_inputs']=True;(cache/'config.json').write_text(json.dumps(config))
                done['config_sha256']=sha256_file(cache/'config.json');done['artifacts']['native_inputs.npz']={'size':(cache/'native_inputs.npz').stat().st_size,'sha256':sha256_file(cache/'native_inputs.npz')}
                (cache/'completed.json').write_text(json.dumps(done))
            plan=json.loads((ROOT/'configs/cellbench-strong-readout-v1.json').read_text())
            plan.update(counts_protocol=str(root/'protocol.json'),layouts={'fixture':{'cell':2,'dataset':1}},alphas=[.01,1],rbf_bandwidths=[.5,2])
            path=root/'strong.json';path.write_text(json.dumps(plan))
            spec=importlib.util.spec_from_file_location('strong_entry_fixture',ROOT/'scripts/run_cellbench_strong_readouts.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            argv=['entry','--protocol',str(path),'--representation-cache',str(cache),'--run-id','fixture']
            if report_parts:argv.append('--report-native-parts')
            if input_control:argv+=['--native-input-features','--reference-representation-cache',str(old)]
            with patch('sys.argv',argv),patch.dict(os.environ,{'SLURM_JOB_ID':'unit','EMFM_JOB_SOURCE_COMMIT':'test'}),\
                    patch('emfm.data.cellbench_task.load_cellbench_cache',return_value=(data,{},{})),redirect_stdout(io.StringIO()):
                module.main()
            output=root/'runs/deconvolution/fixture';done=json.loads((output/'completed.json').read_text())
            self.assertEqual(done['eligible_folds'],8)
            rows=[json.loads(x) for x in (output/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),(48 if report_parts else 24)+(8 if input_control else 0));self.assertTrue(all(r['checkpoint_replay_verified'] for r in rows))
            if input_control:
                saved_config=json.loads((output/'config.json').read_text())
                self.assertEqual(saved_config['native_input_replay']['maximum_absolute_embedding_difference'],0)
                self.assertEqual(sum(r['model']=='native-input-bag_validation_selected_readout' for r in rows),8)
            for folder in (p for p in output.iterdir() if p.is_dir()):
                split=json.loads((folder/'split.json').read_text());roles=split['outer_roles']
                self.assertFalse(set(split['inner_training'])&set(split['inner_validation']))
                self.assertFalse((set(split['inner_training'])|set(split['inner_validation']))&set(roles['evaluation']))
                self.assertEqual(set(split['final_refit']),set(roles['reference'])|set(roles['final_calibration']))
                selections=json.loads((folder/'selection.json').read_text())
                self.assertEqual(len(selections['native']['choices']),18)
                for s in selections.values():
                    self.assertEqual(s['selected']['validation_macro_mse'],min(r['validation_macro_mse'] for r in s['choices']))
                if report_parts:
                    part=selections['native']['selected']['feature_space']
                    with np.load(folder/'predictions.npz',allow_pickle=False) as saved:
                        np.testing.assert_allclose(saved['native_validation_selected_readout'],
                            saved['native_'+part+'_validation_selected_readout'],atol=1e-10,rtol=1e-10)


if __name__=='__main__':unittest.main()
