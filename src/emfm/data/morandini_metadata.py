"""Audit literal subject/accession joins and unchanged nested flow measurements."""
from collections import Counter
import csv
import math
from pathlib import Path
from statistics import median


IDENTIFIERS=('Subject','GSM_rna','SRR_rna')
FLOW=('Monocytes','Granulocytes','Lymphocytes','B_Cells','NK_Cells','T_Cells','CD4_T_Cells','CD8_T_Cells')


def _identity(value):
    return bool(value and value.strip() and value not in ('NA','NaN','nan','None','NULL'))


def _number(value):
    try:
        result=float(value)
    except (TypeError,ValueError):return None
    return result if math.isfinite(result) else None


def _summary(values):
    observed=[value for value in values if value is not None]
    return {'observed':len(observed),'missing':len(values)-len(observed),
            'minimum':min(observed) if observed else None,'median':median(observed) if observed else None,
            'maximum':max(observed) if observed else None}


def audit_morandini_metadata(path,sample_ids):
    with Path(path).open(encoding='utf-8-sig',newline='') as handle:
        reader=csv.DictReader(handle,delimiter='\t');columns=reader.fieldnames;rows=list(reader)
    required=set(IDENTIFIERS+FLOW+('Age','Sex'))
    if not required.issubset(columns or []):raise ValueError('Exact original Morandini metadata fields required')
    ids=list(sample_ids);subjects=[row['Subject'] for row in rows]
    result={'scope':'Literal original metadata join and unchanged gating totals; no reconstructed target or guessed alias.',
        'metadata_rows':len(rows),'metadata_unique_subjects':len({value for value in subjects if _identity(value)}),
        'metadata_missing_subjects':sum(not _identity(value) for value in subjects),
        'metadata_repeated_subjects':sorted(subject for subject,n in Counter(subjects).items() if n>1 and _identity(subject)),
        'donor_grouping_verified':False,'fraction_denominator_verified':False,'sample_ids':ids}
    candidates={};overlaps={}
    for column in IDENTIFIERS:
        index={}
        for row in rows:index.setdefault(row[column],[]).append(row)
        overlaps[column]=sum(value in index for value in ids)
        if ids and all(_identity(value) and len(index.get(value,[]))==1 and _identity(index[value][0]['Subject']) for value in ids):
            candidates[column]=[index[value][0] for value in ids]
    result['literal_identifier_overlap']=overlaps
    if len(set(ids))!=len(ids):
        result['status']='duplicate_expression_sample_ids';return result
    if not candidates:
        result['status']='no_complete_unambiguous_literal_join';return result
    mappings={tuple(row['Subject'] for row in selected) for selected in candidates.values()}
    if len(mappings)!=1:
        result['status']='conflicting_donor_mappings';return result
    column=next(iter(candidates));selected=candidates[column];groups=[row['Subject'] for row in selected]
    result.update(status='complete_literal_join',matching_identifier_columns=list(candidates),
        donor_grouping_verified=True,donor_ids=groups,unique_donors=len(set(groups)),
        repeated_donor_ids=sorted(subject for subject,n in Counter(groups).items() if n>1),
        age=_summary([_number(row['Age']) for row in selected]),sex=dict(Counter(row['Sex'] for row in selected)))
    values={name:[_number(row[name]) for row in selected] for name in FLOW}
    result['original_flow_fields']={name:_summary(v) for name,v in values.items()}
    def combine(names):
        return [sum(parts) if all(value is not None for value in parts) else None for parts in zip(*(values[name] for name in names))]
    totals={'coarse_sum':combine(('Monocytes','Granulocytes','Lymphocytes')),
            'lymphocyte_children_sum':combine(('B_Cells','NK_Cells','T_Cells')),
            'T_children_sum':combine(('CD4_T_Cells','CD8_T_Cells'))}
    for key,parent in (('lymphocyte_children_sum','Lymphocytes'),('T_children_sum','T_Cells')):
        totals[key+'_minus_parent']=[x-y if x is not None and y is not None else None for x,y in zip(totals[key],values[parent])]
    result['gating_total_diagnostics']={name:_summary(value) for name,value in totals.items()}
    return result
