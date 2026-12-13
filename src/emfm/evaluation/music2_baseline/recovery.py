"""Recover only an audited post-fit export failure; never refit a baseline."""
import json,os,re,subprocess
from pathlib import Path
import numpy as np
from .contracts import ordered_predictions,source_rna_readout,state_roles,validate_reference
from .study import digest,find_original,validate_parent,write


def known_export_failure(message):
    text=re.sub(r'\s+',' ',str(message))
    return ('writeLines(result$DE.genes,' in text and 'removed-genes.txt' in text
            and 'can only write character objects' in text)


def recover_state(folder,meta,output,*,rscript,r_library,storage_root):
    if not os.environ.get('SLURM_JOB_ID'):raise ValueError('Export validation and metric replay require Slurm')
    folder=Path(folder);output=Path(output);old=folder/'native'
    failure=json.loads((folder/'failure.json').read_text())
    if not known_export_failure(failure['error']):raise ValueError('Only the known post-fit null-list export failure is recoverable')
    required=['native-result.rds','cell-fractions.tsv','full-source-yields.tsv','output-ids.txt',
              'ids.tsv','roles.tsv','types.tsv','donors.tsv','queries.tsv','reference.mtx','call.json']
    hashes={name:digest(old/name) for name in required}
    call=json.loads((old/'call.json').read_text())
    if (call['function']!='music2' or call['excluded_donor']!=meta['donor']
            or call['seed']!=meta['seed'] or call['truth_or_phenotype_passed']):raise ValueError('Exact original native call required')
    types=np.loadtxt(old/'types.tsv',dtype=int,ndmin=1)
    donors=np.loadtxt(old/'donors.tsv',dtype=str,ndmin=1)
    validate_reference(types,donors,int(types.max()+1),meta['donor'])
    parent=find_original(storage_root,'deconvolution-state-mixture',meta['parent_manifest_sha256'])
    specification=validate_parent(parent,meta['parent_manifest_sha256'])
    if specification['donor']!=meta['donor']:raise ValueError('Original heldout state donor required')
    generation=json.loads((parent/'generation.json').read_text())
    from emfm.evaluation.dssc_major.workflow import original_state_rows
    with np.load(parent/'query-counts.npz',allow_pickle=False) as z:
        y=z['counts'];original_state_rows(generation,y,z['generator_qualified'])
    queries=np.loadtxt(old/'queries.tsv',delimiter='\t',ndmin=2)
    np.testing.assert_array_equal(queries[:25],y)
    ids=(old/'ids.tsv').read_text().splitlines();roles=(old/'roles.tsv').read_text().splitlines()
    if ids[:25]!=['query_'+str(i) for i in range(25)] or roles[:25]!=state_roles(generation).tolist():
        raise ValueError('All unchanged original query identities and roles required')
    expected=25 if meta['mode']=='native-cohort' else 39
    if len(ids)!=expected or queries.shape[0]!=expected:raise ValueError('Original full cohort required')
    script=Path(__file__).resolve().parents[4]/'scripts/music2_baseline/recover_native_export.R'
    result=subprocess.run([str(rscript),'--vanilla',str(script),str(old),str(output),str(r_library)],
                          capture_output=True,text=True,timeout=120)
    output.mkdir(parents=True,exist_ok=True)
    (output/'export.stdout').write_text(result.stdout);(output/'export.stderr').write_text(result.stderr)
    if result.returncode:raise RuntimeError('Native RDS/text/ID/export validation failed: '+result.stderr[-1500:])
    for name,sha in hashes.items():
        if digest(old/name)!=sha:raise ValueError('Original native artifact changed during read-only recovery')
    detail=json.loads((output/'status.json').read_text())
    cell=ordered_predictions(np.loadtxt(output/'cell-fractions.tsv',delimiter='\t',ndmin=2),
                             (output/'output-ids.txt').read_text().splitlines(),ids)
    mass=np.loadtxt(output/'full-source-yields.tsv',ndmin=1);rna=source_rna_readout(cell,mass)
    np.savez_compressed(output/'predictions.npz',native_cell_fraction=cell,source_yield_RNA=rna,
                        source_yield=mass,ids=np.asarray(ids))
    rows=[]
    for i,old_row in enumerate(generation):
        truth=np.asarray(old_row['truth'],float)
        rows.append({**{k:old_row[k] for k in ['scenario','strength','noise_seed','counts_sha256','truth','actual_type_counts']},
            'donor':meta['donor'],'method':'MuSiC2-'+meta['mode'],'seed':meta['seed'],
            'prediction':rna[i].tolist(),'native_cell_fraction':cell[i].tolist(),
            'MSE':float(np.mean((rna[i]-truth)**2)),'native_budget_output_valid':True,
            'stationarity_qualified':bool(detail['native_convergence']),'query_truth_used_for_inference':False,
            'export_recovered_without_refit':True})
    write(output/'recovery-audit.json',{'original_job_id':meta['job_id'],'original_source_commit':meta['source_commit'],
        'original_manifest_sha256':digest(folder/'completed.json'),'original_native_sha256':hashes,
        'original_failure':failure,'estimator_called':False,'original_artifacts_unchanged':True})
    return rows,detail
