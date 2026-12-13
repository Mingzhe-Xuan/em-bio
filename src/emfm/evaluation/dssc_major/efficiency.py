"""Exact frozen GPGA source geometry for matched fresh-process measurements."""
import json
from pathlib import Path

import numpy as np


def gpga_geometry(parent,item,data,source,plan,*,learn):
    from emfm.evaluation.count_supported_programs.inputs import source_reference
    from emfm.evaluation.count_supported_programs.fitting import prepare_count_programs
    parent=Path(parent)
    if item['dataset'] in ['kang','baron']:
        from emfm.evaluation.efficiency.primary import original_sources
        counts=original_sources(data,source,item)
        cases=json.loads((parent/'cases.json').read_text())
        matches=[i for i,c in enumerate(cases) if c['dataset']==item['dataset'] and c['case_id']==item['fold']]
        if len(matches)!=1:raise ValueError('Exact original biological fold required')
        name='case'+str(matches[0]);identity=item['dataset']+'|'+item['fold']
        reference,common=source_reference(counts,[plan['biological_reference_pseudocount'][item['dataset']]]*len(counts))
    else:
        audits=json.loads((parent/'program-audits.json').read_text())
        matches=[r for r in audits if r['first_fold']==item['fold']]
        if len(matches)!=1:raise ValueError('Predeclared first original technical fold required')
        audit=matches[0];name=audit['geometry'];identity=name;groups=audit['reference']['actual_groups_by_type']
        counts=[];used=[]
        for kind,names in enumerate(groups):
            columns=[]
            for group in names:
                if item['dataset']=='gse220605':
                    # The immutable external bundle stores individual pure-library
                    # IDs here, whereas native GPGA groups those same libraries.
                    matches=[r for r in audit['reference']['source_libraries']
                             if r['type']==kind and str(r['group'])==str(group)]
                    if len(matches)!=1:raise ValueError('One original group/library identity record required')
                    ids=list(map(str,matches[0]['source_ids']))
                    rows=np.flatnonzero((data['source_types']==kind)&np.isin(data['source_groups'].astype(str),ids))
                    if len(set(ids))!=len(ids) or len(rows)!=len(ids) or set(data['source_groups'][rows].astype(str))!=set(ids):
                        raise ValueError('Exact complete original pure-library identities required')
                else:
                    rows=np.flatnonzero((data['source_types']==kind)&(data['source_groups'].astype(str)==str(group)))
                if not len(rows):raise ValueError('Every actual original source group required')
                used.extend(rows.tolist());columns.append(np.asarray(source[rows].sum(0)).ravel())
            counts.append(np.column_stack(columns))
        if sorted(used)!=list(range(source.shape[0])):raise ValueError('All and only original source rows required')
        reference,common=source_reference(counts,[item['pseudocount']/len(names) for names in groups],group_names=groups)
    with np.load(parent/'program-references.npz',allow_pickle=False) as z:
        np.testing.assert_allclose(reference,z[name+'_reference'],atol=1e-14,rtol=0)
        original=z[name+'_count'].copy()
    if learn:
        parts,_,fit=prepare_count_programs(reference,counts,plan,identity,
            common_reference=common,allow_fractional_counts=item['dataset']=='gse220605')
        if not fit['converged']:raise ValueError('Full source program fit must qualify for valid cold timing')
        np.testing.assert_array_equal(parts['count'],original)
    else:parts={'count':original}
    return reference,parts


def gpga_query_batch(y,reference,parts,plan,*,fractional=False):
    from emfm.models.template_gene_context import TemplateGeneContext
    from emfm.models.template_gene_context.ecme import fit_strict_free
    from emfm.models.shared_program_deconvolution import ProgramFitSettings
    from emfm.evaluation.count_supported_programs.fitting import fit_case
    outputs=[];valid=[]
    for row in y:
        raw=fit_strict_free(TemplateGeneContext(row,reference,np.empty((len(row),0))),
                           settings=ProgramFitSettings(**plan['fit_settings']))
        result=fit_case(row,reference,'shared_count4',parts,plan,raw_joint=raw['joint_weights'],
                        allow_fractional_counts=fractional)
        outputs.append(result['weights']);valid.append(result['converged'])
    return np.asarray(outputs),np.asarray(valid,bool)
