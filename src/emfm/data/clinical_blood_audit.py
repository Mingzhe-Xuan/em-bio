"""Inspect raw source objects and pair axes without inferring biological labels."""
import csv
from collections import Counter
import os
from pathlib import Path
import re
import subprocess


def _table(path):
    with Path(path).open(encoding='utf-8',newline='') as handle:
        return list(csv.DictReader(handle,delimiter='\t'))


def inspect_resource(path, rscript, output):
    path=Path(path).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Refuse to overwrite an inspection')
    caller=Path(__file__).resolve().parents[3]/'scripts/inspect_clinical_resource.R'
    environment=dict(os.environ);environment['LC_ALL']='C'
    result=subprocess.run([str(rscript),'--vanilla',str(caller),str(path),str(output)],
                          capture_output=True,text=True,encoding='utf-8',errors='replace',
                          env=environment,check=True,timeout=180)
    summary={row['key']:row['value'] for row in _table(output/'summary.tsv')}
    axes={}
    for name in ('rows','columns','labels','names','object_names'):
        p=output/(name+'.tsv')
        if p.exists():axes[name]=[row['value'] for row in _table(p)]
    return {'summary':summary,'axes':axes,'r_stdout':result.stdout,'r_stderr':result.stderr}


def _valid_axis(values, expected):
    return expected>0 and len(values)==expected and len(set(values))==len(values) and all(value.strip() for value in values)


def matrix_axes_valid(item):
    s=item['summary'];a=item['axes']
    return (s.get('kind')=='numeric_matrix' and
            _valid_axis(a.get('rows',[]),int(s['nrow'])) and _valid_axis(a.get('columns',[]),int(s['ncol'])))


def pair_sample_axes(counts, facs):
    if not matrix_axes_valid(counts) or not matrix_axes_valid(facs):
        return {'status':'invalid_or_missing_matrix_axes','fraction_target_verified':False}
    ids=counts['axes']['columns'];observed=set(ids);a=facs['axes']
    overlaps={name:len(observed & set(a[name])) for name in ('rows','columns')}
    candidates=[name for name in overlaps if overlaps[name]>0]
    if len(candidates)!=1:
        return {'status':'ambiguous_sample_axis' if candidates else 'no_sample_identifiers_match',
                'axis_overlap':overlaps,'fraction_target_verified':False}
    axis=candidates[0];truth_ids=a[axis];truth_index={value:i for i,value in enumerate(truth_ids)}
    components=a['columns' if axis=='rows' else 'rows'];summary=facs['summary']
    total_min=summary.get(('row' if axis=='rows' else 'column')+'_total_min')
    total_max=summary.get(('row' if axis=='rows' else 'column')+'_total_max')
    hint='not_certified'
    if total_min not in (None,'NA','NaN') and total_max not in (None,'NA','NaN'):
        if abs(float(total_min)-1)<1e-6 and abs(float(total_max)-1)<1e-6:hint='observed_totals_one'
        elif abs(float(total_min)-100)<1e-6 and abs(float(total_max)-100)<1e-6:hint='observed_totals_100'
    return {'status':'exact_sample_set' if set(truth_ids)==observed else 'partial_sample_set',
            'facs_sample_axis':axis,'axis_overlap':overlaps,'components':components,
            'counts_sample_ids':ids,'facs_sample_ids':truth_ids,
            'matched_count_positions':[i for i,value in enumerate(ids) if value in truth_index],
            'facs_positions_in_count_order':[truth_index[value] for value in ids if value in truth_index],
            'count_samples_without_facs':[value for value in ids if value not in truth_index],
            'facs_samples_without_counts':[value for value in truth_ids if value not in observed],
            'sample_total_min':total_min,'sample_total_max':total_max,'numeric_total_hint':hint,
            'fraction_target_verified':False,'donor_grouping_verified':False}


def summarize_clinical_inspections(items):
    report={'scope':'Unfitted original object/axis/numeric audit; no normalization, imputation, or guessed identifiers.',
            'benchmark_frozen':False,'donor_grouping_verified':False,'cohorts':{},'resources':{}}
    for name,item in items.items():
        report['resources'][name]={'summary':item['summary'],'matrix_axes_valid':matrix_axes_valid(item),
             'r_stdout':item['r_stdout'],'r_stderr':item['r_stderr'],
             'axis_lengths':{key:len(values) for key,values in item['axes'].items()},
             'axis_examples':{key:values[:5] for key,values in item['axes'].items()}}
    reference=items['linsley_purified_counts.rds'];labels=items['linsley_purified_pure_cell_type.rds']
    reference_genes=set(reference['axes'].get('rows',[]));reference_ids=reference['axes'].get('columns',[])
    label_values=labels['axes'].get('labels',[]);label_names=labels['axes'].get('names',[])
    label_pairing=(matrix_axes_valid(reference) and _valid_axis(label_names,len(reference_ids))
        and len(label_values)==len(reference_ids) and set(label_names)==set(reference_ids)
        and labels['summary'].get('missing_label_values')=='0'
        and labels['summary'].get('missing_label_ids')=='0' and all(value.strip() for value in label_values))
    report['reference']={'matrix_axes_valid':matrix_axes_valid(reference),'samples':len(reference_ids),
        'label_length':len(label_values),'label_names_match_samples':bool(label_names) and set(label_names)==set(reference_ids),
        'label_position_length_matches':len(label_values)==len(reference_ids),
        'label_names_available':bool(label_names),'original_classes':sorted(set(label_values)),
        'label_sample_pairing_verified':label_pairing,
        'class_sample_counts':dict(sorted(Counter(label_values).items())) if label_pairing else {},
        'class_mapping_verified':False}
    for cohort in ('morandini','hoek','finotello'):
        extension='rds' if cohort=='morandini' else 'csv'
        counts=items[f'{cohort}_counts.{extension}'];facs=items[f'{cohort}_facs.{extension}']
        paired=pair_sample_axes(counts,facs);genes=set(counts['axes'].get('rows',[]))
        paired.update(common_exact_reference_genes=len(genes & reference_genes),count_gene_ids=len(genes),
            ensembl_like_gene_ids=sum(bool(re.fullmatch(r'ENSG\d+(\.\d+)?',gene)) for gene in genes),
            raw_count_provenance_verified=False)
        report['cohorts'][cohort]=paired
    return report
