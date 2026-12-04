"""Audit CellBench platform-transfer availability before choosing model results."""
from collections import Counter
import hashlib
import json

import numpy as np

from .cellbench import COMPONENTS
from .cellbench_task import SOURCE_COMPOSITIONS,split_cellbench_records


def audit_platform_design(data,plan):
    platforms=plan['platforms'];amounts=plan['held_amounts_pg']
    if (len(platforms)!=2 or set(platforms)!={'celseq2','sortseq'}
            or sorted(amounts)!=[3.75,7.5,15,30] or set(data)!=set(platforms)):
        raise ValueError('Both original platforms and all four held amounts required')
    report={'benchmark_frozen':False,'performance_observed':False,'platforms':{},'matched_availability':[],
            'scope':'Shared-RNA technical platform stress design; not independent biological replication'}
    gene_sets=[];cells={}
    for tech in platforms:
        item=data[tech];genes=np.asarray(item['gene_ids']);records=item['records']
        if (genes.ndim!=1 or not len(genes) or len(set(genes.tolist()))!=len(genes)
                or any(not str(g).strip() for g in genes) or item['counts'].shape!=(len(records),len(genes))):
            raise ValueError('Complete unique original gene axis and source row dimensions required')
        gene_sets.append(set(genes.tolist()));counts=Counter();outer={}
        for amount in amounts:
            fold=split_cellbench_records(records,item['fractions'],amount,plan['split'])
            outer[str(amount)]={'eligible':fold['eligible'],
                'roles':{key:len(rows) for key,rows in fold['roles'].items()},
                'reference_per_source':{name:int(np.sum(fold['pure_components'][fold['roles']['reference']]==k))
                                        for k,name in enumerate(COMPONENTS)}}
        for record in records:
            meta=record['source_metadata'];counts[(float(meta['mRNA_amount']),str(meta['mix']))]+=1
        cells[tech]=counts
        report['platforms'][tech]={'measured_wells':len(records),'exact_human_genes':len(genes),
            'availability':[{'amount_pg':amount,'mix_id':mix,'wells':counts[(amount,mix)]}
                            for amount in amounts for mix in SOURCE_COMPOSITIONS],
            'original_outer_folds':outer}
    common=sorted(set.intersection(*gene_sets))
    if not common:raise ValueError('Positive exact common gene support required')
    report['exact_shared_genes']=len(common)
    report['exact_shared_gene_axis_sha256']=hashlib.sha256(json.dumps(common,separators=(',',':')).encode()).hexdigest()
    for amount in amounts:
        for mix in SOURCE_COMPOSITIONS:
            available={tech:cells[tech][(amount,mix)] for tech in platforms}
            report['matched_availability'].append({'amount_pg':amount,'mix_id':mix,
                'available_by_platform':available,'matched_wells_per_platform':min(available.values())})
    report['matched_wells_each_platform']=sum(row['matched_wells_per_platform'] for row in report['matched_availability'])
    report['all_original_outer_folds_eligible']=all(
        fold['eligible'] for item in report['platforms'].values() for fold in item['original_outer_folds'].values())
    return report
