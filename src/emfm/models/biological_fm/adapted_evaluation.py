"""Accept original-budget complete adapted producers before reading query truth."""
from pathlib import Path
import json
from emfm.data.download import sha256_file
from emfm.evaluation.external_baselines.io import validated_method_run

MODELS={'state100m':'lora','state600m':'lora','geneformer-v1':'pseudo','geneformer-cancer104m':'pseudo'}


def validate_adaptation(directory,status,source,manifest_sha,model,code):
    if model not in MODELS:raise ValueError('All original supported adapted model identities required')
    stage=MODELS[model];root=Path(directory);code=Path(code)
    done=validated_method_run(root,status,source,manifest_sha)
    frozen=json.loads((code/'configs/deconvolution-biological-native-frozen-v1.json').read_text())['input_parent']
    native=json.loads((code/'configs/deconvolution-biological-native-frozen-producers-v1.json').read_text())[model]
    budget='native-proportion-adaptation-v2.json' if stage=='lora' else 'pseudomixture-readout-v1.json'
    if (done.get('model')!=model or done.get('original_cases')!=20 or not done.get('query_predictions_written')
            or not done.get('native_loader_replay_verified') or not done.get('checkpoint_replay_verified')
            or not done.get('frozen_base_versions_unchanged') or done.get('evaluation_truth_loaded') is not False
            or done.get('real_mixture_training_labels')!=0 or done.get('parents')!={'prepared':frozen,'native':native}
            or done.get('protocol_sha256')!=sha256_file(code/('configs/deconvolution-biological-'+stage+'-v1.json'))
            or done.get('budget_sha256')!=sha256_file(code/'configs'/budget)
            or (stage=='lora' and (done.get('diagnostic_only') is not False or done.get('checkpoint_replay_scope')!='outer-query' or not done.get('integration')))):
        raise ValueError('Complete query-blind original-budget adapted producer required; no diagnostic/frozen substitution')
    index=json.loads((root/'index.json').read_text())
    if (len(index)!=20 or len({(r['dataset'],r['fold']) for r in index})!=20
            or {d:sum(r['dataset']==d for r in index) for d in ['kang','baron']}!={'kang':16,'baron':4}):
        raise ValueError('All original20 adapted cases required, no successful subset')
    expected_views={'mean-last','mean-penultimate','concatenated-native-views'}
    if model=='geneformer-cancer104m':expected_views|={'cls-last','cls-penultimate'}
    for r in index:
        name=r['directory']
        if Path(name).name!=name or name in ['.','..'] or not r['checkpoint_replay_verified']:
            raise ValueError('Safe exact case and independently replayed adaptation head required')
        for filename in ['audit.json','selection.json','predictions.npz']:
            if name+'/'+filename not in done['artifacts']:raise ValueError('Every declared original adapted case artifact required')
        audit=json.loads((root/name/'audit.json').read_text())
        if not audit['checkpoint_replay_verified'] or audit['evaluation_truth_loaded'] is not False:
            raise ValueError('Each saved adapted case must be query-blind and independently replayed')
        if stage=='lora':
            if (audit['candidate_checkpoints']!=37 or not audit['frozen_base_versions_unchanged']
                    or not audit['query_predictions_written'] or audit['checkpoint_replay_scope']!='outer-query'
                    or not 0<=audit['captured_token_replay_maximum_difference']<=1e-4
                    or name+'/adaptation.pt' not in done['artifacts']):
                raise ValueError('Every original37-checkpoint native LoRA case and actual query replay required')
        else:
            if (audit['actual_pseudo_samples_per_phase']!=1024 or audit['real_mixture_training_labels']!=0
                    or set(audit['native_views'])!=expected_views or audit['candidate_checkpoints']!=6*len(expected_views)
                    or any(name+'/'+v+'_head.npz' not in done['artifacts'] for v in expected_views)):
                raise ValueError('Every original1024-sample/all-view/all-head pseudo case required')
    return index,done
