import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import sparse

from emfm.data.download import sha256_file
from emfm.data.clinical_native import clinical_native_blocks,align_clinical_state_blocks,reference_feature_spaces
from emfm.data.clinical_flow_inputs import assemble_clinical_inputs
from emfm.data.geneformer_embeddings import validate_embedding_axes,native_view_names
from test_clinical_flow_inputs import fixture


class ClinicalNativeTests(unittest.TestCase):
    def test_exact_three_block_roles_pools_and_independence_from_observed_targets(self):
        previous=Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory);parent=Path('inputs');parent.mkdir();Path('logs').mkdir()
                rna,reference,labels,metadata,protocol=fixture()
                x,r,axes,signature,roles=assemble_clinical_inputs(rna,reference,labels,metadata,protocol)
                Path('protocol.json').write_text(json.dumps(protocol))
                sparse.save_npz(parent/'rna-counts.npz',x);sparse.save_npz(parent/'reference-counts.npz',r)
                np.savez_compressed(parent/'axes.npz',**axes)
                config={'commit':'a'*40,'job_id':'tiny','protocol_sha256':sha256_file('protocol.json')}
                (parent/'config.json').write_text(json.dumps(config))
                def seal():
                    assets={p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in parent.iterdir() if p.name not in ('config.json','completed.json')}
                    (parent/'completed.json').write_text(json.dumps({**config,'config_sha256':sha256_file(parent/'config.json'),
                        'artifacts':assets,'count_cache_replay_verified':True,'model_prediction_fit_performed':False}))
                seal();Path('logs/job-tiny-status.json').write_text(json.dumps({'job_id':'tiny','source_commit':'a'*40,'exit_code':0}))
                plan={'dataset':'morandini-raw-flow-observables','protocol':'protocol.json','protocol_sha256':sha256_file('protocol.json'),
                      'input_directory':'inputs','input_config_sha256':sha256_file(parent/'config.json')}
                Path('plan.json').write_text(json.dumps(plan));blocks,source=clinical_native_blocks('plan.json')
                self.assertEqual([len(b['sample_ids']) for b in blocks],[6,12,6])
                self.assertEqual([set(b['kinds']) for b in blocks],[{'measured'},{'reference-individual'},{'reference-pooled'}])
                self.assertEqual(len({s for b in blocks for s in b['sample_ids']}),24)
                genes=sorted(set(g for block in blocks for g in block['gene_ids']))
                raw,state_axes,vocabularies,coverage=align_clinical_state_blocks(blocks,{g:'ENSG'+str(i+1) for i,g in enumerate(genes)},genes)
                self.assertEqual(raw.shape,(24,6));self.assertEqual(len(vocabularies),3);self.assertEqual(len(coverage),3)
                self.assertEqual(state_axes['sample_ids'].tolist(),[s for b in blocks for s in b['sample_ids']])
                np.testing.assert_array_equal(raw[:6].toarray(),x[:,[list(axes['gene_ids']).index(g) for g in genes]].toarray())
                for k in range(6):
                    np.testing.assert_array_equal(blocks[2]['counts'][k].toarray(),r[axes['reference_components']==k].sum(axis=0))
                native_axes={'sample_ids':np.asarray([s for b in blocks for s in b['sample_ids']]),'kinds':np.asarray([s for b in blocks for s in b['kinds']])}
                view=np.arange(24*7).reshape(24,7).astype(float);view[0]=0
                features,diagnostics=reference_feature_spaces({'view':view},native_axes,axes)
                self.assertEqual(set(features),{'view','view-reference-centroids','view-raw-count-pools','view-coordinates-and-references'})
                self.assertEqual(features['view-coordinates-and-references'].shape,(6,13))
                self.assertTrue(all(np.isfinite(v).all() for v in features.values()));self.assertEqual(diagnostics['view']['zero_norm_measured_rows'],1)
                order=np.arange(24)[::-1];again,_=reference_feature_spaces({'view':view[order]},{k:v[order] for k,v in native_axes.items()},axes)
                for name in features:np.testing.assert_array_equal(features[name],again[name])
                with self.assertRaises(ValueError):reference_feature_spaces({'view':view[:-1]},{k:v[:-1] for k,v in native_axes.items()},axes)
                axes['observed_flow'][:]=np.nan;np.savez_compressed(parent/'axes.npz',**axes);seal()
                changed_features,_=reference_feature_spaces({'view':view},native_axes,axes)
                for name in features:np.testing.assert_array_equal(features[name],changed_features[name])
                changed,_=clinical_native_blocks('plan.json')
                for before,after in zip(blocks,changed):
                    np.testing.assert_array_equal(before['counts'].toarray(),after['counts'].toarray())
                    self.assertEqual(before['sample_ids'],after['sample_ids'])
                plan['input_config_sha256']='0'*64;Path('plan.json').write_text(json.dumps(plan))
                with self.assertRaises(ValueError):clinical_native_blocks('plan.json')
            finally:os.chdir(previous)

    def test_individual_reference_kind_requires_explicit_clinical_permission(self):
        axes={'sample_ids':np.asarray(['sample','ref','pool']),
              'kinds':np.asarray(['measured','reference-individual','reference-pooled'])}
        views={name:np.ones((3,768),dtype=np.float32) for name in native_view_names('V2')}
        with self.assertRaises(ValueError):validate_embedding_axes(views,axes,'V2')
        validate_embedding_axes(views,axes,'V2',allow_individual_references=True)
        axes['kinds'][1]='unregistered'
        with self.assertRaises(ValueError):validate_embedding_axes(views,axes,'V2',allow_individual_references=True)


if __name__=='__main__':unittest.main()
