"""Normalize independent source truth/identities before freezing predictions."""
import argparse
import json
import os
from pathlib import Path
import re
import time


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True)
    p.add_argument('--source-cache',type=Path,default=Path('runs/independent-audit/gse220605_20261204_v1'))
    args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real independent preparation requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Basename run ID required')
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.data.independent_mixture import cell_number_truth,independent_sample_axes
    from emfm.data.cellbench_embedding import load_symbol_dictionary
    started=time.perf_counter();source=args.source_cache
    config=json.loads((source/'config.json').read_text());done=json.loads((source/'completed.json').read_text())
    status=json.loads(Path('logs/job-'+done['job_id']+'-status.json').read_text())
    if (done['config_sha256']!='dc8a5607a38db797efc76d3a61e274fe3969a8158df136b8ce252174836f2b55'
            or sha256_file(source/'config.json')!=done['config_sha256'] or status['exit_code']!=0
            or status['source_commit']!=done['commit'] or config['commit']!=done['commit']):
        raise ValueError('Exact successful independent source audit required')
    for name,r in done['artifacts'].items():
        path=source/name
        if path.stat().st_size!=r['size'] or sha256_file(path)!=r['sha256']:raise ValueError('Independent source artifact integrity failed')
    truth=cell_number_truth(json.loads((source/'published_composition_table.json').read_text()))
    with np.load(source/'expression.npz',allow_pickle=False) as z:
        x=z['values'];genes=z['gene_ids'];samples=z['sample_ids']
    axes=independent_sample_axes(samples,truth)
    if x.shape!=(36,len(genes)) or not np.isfinite(x).all() or np.any(x<0) or np.any(x!=np.rint(x)):
        raise ValueError('Verified nonnegative integer source expression required')
    symbolmap,dictionary_record=load_symbol_dictionary('cache/foundation-source-archives','configs/geneformer-native-source.json')
    ensembl=np.asarray([bool(re.fullmatch(r'ENSG\d+(\.\d+)?',g)) for g in genes])
    symbol=np.asarray([not e and g in symbolmap for g,e in zip(genes,ensembl)])
    unknown=~(ensembl|symbol);ids=np.asarray([g.split('.')[0] if e else symbolmap.get(g,'') for g,e in zip(genes,ensembl)])
    unique,counts=np.unique(ids[ids!=''],return_counts=True)
    audit={'gene_axis_categories':{'ensembl':int(ensembl.sum()),'exact_publisher_symbol':int(symbol.sum()),'unresolved':int(unknown.sum())},
        'unresolved_examples':genes[unknown][:100].tolist(),'ensembl_examples':genes[ensembl][:10].tolist(),
        'symbol_examples':genes[symbol][:10].tolist(),'duplicate_mapped_ids':unique[counts>1].tolist(),
        'mapped_library_fraction':(x[:,~unknown].sum(axis=1)/x.sum(axis=1)).tolist(),
        'dictionary':dictionary_record,'sample_aliases':{'Thp1':'THP1'},
        'source_assembly_conflict':'Source processing describes GRCh38/GENCODE v32 but assembly field says hg19; no coordinate remapping performed',
        'units':'Source RSEM read-count matrix; integer values do not establish independent UMI molecules',
        'scope':'Identity/truth/gene-axis preparation only; no predictions or evaluation scores'}
    output=Path('runs/independent-prepared')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    c={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'source_cache':str(source),
       'source_config_sha256':done['config_sha256'],'dictionary':dictionary_record,'primary_target':'nominal-cell-number-fractions'}
    (output/'config.json').write_text(json.dumps(c,indent=2))
    serial=lambda v:v.tolist() if hasattr(v,'tolist') else v
    (output/'truth.json').write_text(json.dumps(truth,default=serial,indent=2))
    (output/'audit.json').write_text(json.dumps(audit,indent=2))
    (output/'split.json').write_text(json.dumps(axes['folds'],default=serial,indent=2))
    np.savez_compressed(output/'expression.npz',values=x,gene_ids=genes,mapped_ensembl_ids=ids,sample_ids=samples,
                        labels=axes['labels'],pure_components=axes['pure_components'],groups=axes['groups'],repeats=axes['repeats'])
    artifacts={q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.name!='config.json'}
    result={**c,'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,'seconds':time.perf_counter()-started,'scope':audit['scope']}
    (output/'completed.json').write_text(json.dumps(result,indent=2));print(json.dumps({'completed':result,'audit':audit}),flush=True)


if __name__=='__main__':main()
