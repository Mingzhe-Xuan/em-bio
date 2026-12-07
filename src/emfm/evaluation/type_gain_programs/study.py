"""No new query fits: original count partitions and real source replicates only."""
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from emfm.evaluation.count_supported_programs.inputs import biological_source_halves,native_source_counts,native_source_halves
from emfm.evaluation.coherent_reference_cone.inputs import complete_group_profiles
from .mechanism import evaluate_source_unit,summarize_units
from .replay import frozen_count_records


def _seed(plan,identity):return int.from_bytes(hashlib.sha256((str(plan['seed'])+'|'+identity).encode()).digest()[:8],'big')


def run_biological(cases,parent,plan,output):
    began=perf_counter();arrays,validation,audits=frozen_count_records(parent);records=[]
    original=json.loads(Path(plan['original_count_protocol']).read_text());saved=json.loads((Path(parent)/'cases.json').read_text())
    if len(cases)!=original['expected_pools'] or len(saved)!=len(cases):raise ValueError('All original unique biological cases required')
    lookup={(r['dataset'],r['case_id']):r for r in validation}
    with gzip.open(Path(output)/'source-traces.jsonl.gz','xt',encoding='utf-8') as trace:
        for i,case in enumerate(cases):
            if (any(saved[i][k]!=case[k] for k in ['case_id','dataset','donor','condition','types'])
                    or not np.array_equal(saved[i]['genes'],case['genes'])
                    or not np.allclose(arrays['case'+str(i)+'_reference'],case['reference'],atol=1e-14,rtol=0)):
                raise ValueError('Exact original count case order, gene panel and reference required')
            source=[np.asarray(case['training_counts'])[:,:,k].T for k in range(len(case['types']))]
            donors=case['training_audit']['training_donors'];names=[[str(s) for s in donors] for _ in source]
            if str(case['donor']) in names[0]:raise ValueError('Whole query donor must be absent')
            halves,_=biological_source_halves(case,seed=original['seed']);frozen=lookup[case['dataset'],case['case_id']]['validation']
            result=evaluate_source_unit(source,names,np.asarray(arrays['case'+str(i)+'_count']),halves,frozen,plan,
                semantics='same_donor',seed=_seed(plan,case['dataset']+'|'+case['case_id']))
            record={'dataset':case['dataset'],'case_id':case['case_id'],'source_donors':donors,'result':result}
            records.append(record);trace.write(json.dumps(record,default=serializable,allow_nan=False)+'\n');trace.flush()
            write_json(Path(output)/'progress.json',{'source_units':len(records),'new_query_fits':0})
            print(json.dumps({'source_gain_case_complete':case['dataset']+'|'+case['case_id']}),flush=True)
    arrays.close();summary={**summarize_units(records),'seconds':perf_counter()-began,'original_partitions_replayed':True}
    write_json(Path(output)/'summary.json',summary);return summary


def run_native(tasks,dataset,metadata,parent,plan,output,*,reference_groups):
    began=perf_counter();arrays,validation,audits=frozen_count_records(parent);records=[];seen={}
    lookup={r['geometry']:r for r in validation};expected=plan['original_native_folds'][dataset]
    if len(tasks)!=expected or len({t['fold'] for t in tasks})!=expected:raise ValueError('All original native folds required')
    with gzip.open(Path(output)/'source-traces.jsonl.gz','xt',encoding='utf-8') as trace:
        for task in tasks:
            r,base,pooling,common,audit=complete_group_profiles(task,reference_groups[task['source']],metadata['pseudocount'])
            key=task['source']+'|'+hashlib.sha256(r.tobytes()+base.tobytes()+common.tobytes()).hexdigest()
            if key in seen:continue
            saved=next(a for a in audits if a['first_fold']==task['fold'] and a['source']==task['source']);name=saved['geometry']
            if not np.allclose(arrays[name+'_reference'],r,atol=1e-14,rtol=0):raise ValueError('Exact original native source geometry required')
            source,units=native_source_counts(task,audit);names=audit['actual_groups_by_type']
            halves,_=native_source_halves(task,units,identity=key,seed=json.loads(Path(plan['original_count_protocol']).read_text())['seed'])
            # RNA input mass is a documented shared technical condition. A GSE
            # repeat number alone cannot establish a cross-type shared driver.
            semantics='known_input_RNA_mass' if dataset=='cellbench' else 'unverified_technical_repeat'
            result=evaluate_source_unit(source,names,np.asarray(arrays[name+'_count']),halves,lookup[name]['validation'],plan,
                semantics=semantics,seed=_seed(plan,name),fractional=dataset=='gse220605')
            record={'dataset':dataset,'geometry':name,'source':task['source'],'first_fold':task['fold'],'result':result}
            records.append(record);seen[key]=name;trace.write(json.dumps(record,default=serializable,allow_nan=False)+'\n');trace.flush()
            write_json(Path(output)/'progress.json',{'source_geometries':len(records),'original_folds':len(tasks),'new_query_fits':0})
            print(json.dumps({'source_gain_geometry_complete':name,'dataset':dataset}),flush=True)
    arrays.close()
    if len(records)!=len(audits):raise ValueError('Every original source geometry retained')
    summary={**summarize_units(records),'seconds':perf_counter()-began,'original_folds':len(tasks),'original_partitions_replayed':True}
    write_json(Path(output)/'summary.json',summary);return summary
