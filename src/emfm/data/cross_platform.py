"""Audit CellBench platform-transfer availability before choosing model results."""
from collections import Counter
import hashlib
import json

import numpy as np

from .cellbench import COMPONENTS
from .cellbench_task import SOURCE_COMPOSITIONS,split_cellbench_records,reference_validation_split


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


def common_platform_data(data,plan):
    """Align literal gene IDs and concatenate original measured rows without sampling."""
    from scipy import sparse
    audit=audit_platform_design(data,plan)
    genes=np.asarray(sorted(set.intersection(*(set(data[t]['gene_ids'].tolist()) for t in plan['platforms']))))
    output={'gene_ids':genes,'audit':audit};matrices=[];ids=[];platforms=[];metadata={key:[] for key in
        ('nominal_fractions','pure_components','mix_ids','amounts_pg')}
    for tech in plan['platforms']:
        item=data[tech];index={g:i for i,g in enumerate(item['gene_ids'].tolist())}
        matrix=item['counts'][:,[index[g] for g in genes]].tocsr()
        if (not np.isfinite(matrix.data).all() or np.any(matrix.data<0)
                or np.any(matrix.data!=np.rint(matrix.data)) or np.any(np.asarray(matrix.sum(axis=1)).ravel()<=0)):
            raise ValueError('Every original well needs positive raw counts on common gene support')
        matrices.append(matrix);ids.extend(tech+':'+r['cell_id'] for r in item['records'])
        platforms.extend([tech]*matrix.shape[0])
        fold=split_cellbench_records(item['records'],item['fractions'],plan['held_amounts_pg'][0],plan['split'])
        for key in metadata:metadata[key].append(fold[key])
    output.update({key:np.concatenate(values,axis=0) for key,values in metadata.items()})
    output.update(counts=sparse.vstack(matrices,format='csr'),sample_ids=np.asarray(ids),platforms=np.asarray(platforms))
    return output


def matched_platform_cases(data,original,protocol):
    """All fixed transfer cases; references/calibration are matched, queries stay complete."""
    arrays=common_platform_data(data,original);audit=arrays['audit'];support=protocol['common_gene_axis']
    if (audit['exact_shared_genes']!=support['genes']
            or audit['exact_shared_gene_axis_sha256']!=support['sorted_exact_ids_sha256']):
        raise ValueError('Exact predeclared common gene support required')
    seeds=protocol['allocation_seeds'];techs=original['platforms'];amounts=original['held_amounts_pg']
    if not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int or s<0 for s in seeds):
        raise ValueError('Unique nonnegative integer allocation seeds required')
    ids=arrays['sample_ids'];platforms=arrays['platforms'];pg=arrays['amounts_pg'];mixes=arrays['mix_ids']
    selected={};availability=[]
    for seed in seeds:
        for amount in amounts:
            for mix in ('1','2','3','4','5'):
                groups={t:np.flatnonzero((platforms==t)&(pg==amount)&(mixes==mix)) for t in techs}
                n=min(map(len,groups.values()))
                for tech,rows in groups.items():
                    prefix='cellbench-platform-match-v1:'+str(seed)+':'+tech+':'+str(float(amount))+':'+mix+':'
                    chosen=sorted(rows,key=lambda i:hashlib.sha256((prefix+ids[i]).encode()).digest())[:n]
                    selected[(seed,tech,float(amount),mix)]=np.asarray(sorted(chosen),dtype=int)
                    availability.append({'seed':seed,'platform':tech,'amount_pg':float(amount),'mix_id':mix,
                                         'available':len(rows),'selected_ids':ids[chosen].tolist()})
    cases=[]
    for seed in seeds:
        for held in amounts:
            def rows(tech,wanted):
                return np.sort(np.concatenate([selected[(seed,tech,float(a),m)]
                    for a in amounts if a!=held for m in wanted]))
            queries={tech:np.flatnonzero((platforms==tech)&(pg==held)&np.isin(mixes,['6','7','8'])) for tech in techs}
            if any(not all(np.any(mixes[q]==m) for m in ('6','7','8')) for q in queries.values()):
                raise ValueError('Every original outer composition on both platforms required')
            for reference in techs:
                refs=rows(reference,('3','4','5'))
                train,validation=reference_validation_split(refs,arrays['pure_components'],ids,
                    protocol['inner_validation_pure_fraction'])
                for calibration in techs:
                    inner_cal=rows(calibration,('1',));val_cal=rows(calibration,('2',))
                    if min(len(inner_cal),len(val_cal))<original['split']['minimum_inner_calibration']:
                        raise ValueError('Complete matched calibration groups required')
                    final_cal=np.sort(np.r_[inner_cal,val_cal]);final=np.sort(np.r_[refs,final_cal])
                    query=np.concatenate(list(queries.values()))
                    cases.append({'name':f'seed{seed}_heldpg{str(held).replace(".","p")}_ref{reference}_cal{calibration}',
                        'seed':seed,'held_amount_pg':float(held),'reference_platform':reference,'calibration_platform':calibration,
                        'reference':refs,'calibration':final_cal,'final':final,'query':query,'queries':queries,
                        'inner':[(np.sort(np.r_[train,inner_cal]),np.sort(np.r_[validation,val_cal]))]})
    return arrays,cases,availability
