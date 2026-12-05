"""Immutable native-count inputs for the original clinical observable task."""
from collections import Counter
import csv
from pathlib import Path

import numpy as np
from scipy import sparse

from .clinical_flow import identifier_hash,prospective_donor_roles


def read_count_export(path):
    genes=[];rows=[]
    with Path(path).open(encoding='utf-8',newline='') as f:
        reader=csv.reader(f,delimiter='\t');header=next(reader,[])
        if len(header)<2 or header[0]!='gene_id' or len(set(header))!=len(header) or any(not s.strip() for s in header):
            raise ValueError('Unique literal gene and sample export header required')
        for row in reader:
            if len(row)!=len(header):raise ValueError('Complete exact source count row width required')
            genes.append(row[0]);rows.append(np.asarray(row[1:],dtype=float))
    genes=np.asarray(genes,dtype=str);ids=np.asarray(header[1:],dtype=str)
    values=np.vstack(rows) if rows else np.empty((0,len(ids)))
    if (not len(genes) or len(set(genes))!=len(genes) or any(not g.strip() for g in genes)
            or ids.tolist()!=header[1:] or not np.isfinite(values).all() or np.any(values<0)
            or np.any(values!=np.rint(values)) or np.any(values>2**53-1)):
        raise ValueError('Complete unique axes and exact finite nonnegative integer source counts required')
    return {'counts':sparse.csr_matrix(values.T.astype(np.int64)),'gene_ids':genes,'sample_ids':ids}


def assemble_clinical_inputs(rna,reference,label_rows,metadata,plan,*,signature_floor=1e-12):
    expected=plan['expected_counts'];ids=rna['sample_ids'];ref_ids=reference['sample_ids']
    if (len(ids)!=expected['rna_samples'] or len(ref_ids)!=expected['reference_libraries']
            or len(rna['gene_ids'])!=expected['raw_genes'] or len(reference['gene_ids'])!=expected['reference_genes']
            or identifier_hash(ids.tolist())!=plan['expected_rna_id_sha256']
            or not np.isfinite(signature_floor) or signature_floor!=1e-12):
        raise ValueError('Exact original clinical count axes and fixed signature floor required')
    labels={r['sample']:r['pure_cell_type'] for r in label_rows};components=list(plan['external_reference']['class_sample_counts'])
    if (len(labels)!=len(label_rows) or set(labels)!=set(ref_ids.tolist())
            or dict(Counter(labels.values()))!=plan['external_reference']['class_sample_counts']):
        raise ValueError('All literal external reference samples and original source classes required')
    by_id={r['GSM_rna']:r for r in metadata}
    if len(by_id)!=len(metadata) or set(by_id)!=set(ids.tolist()):raise ValueError('Exact original metadata/count IDs required')
    paired=[str(s) for s in ids if str(s) not in set(plan['unpaired_rna_excluded_from_supervised_evaluation'])]
    if len(paired)!=expected['paired_subjects'] or identifier_hash(paired)!=plan['expected_facs_id_sha256']:
        raise ValueError('Complete fixed paired-subject set required')
    subjects={s:by_id[s]['Subject'] for s in paired};roles=prospective_donor_roles(subjects,plan)
    fields=plan['original_metadata_flow_fields'];targets=np.asarray([[float(by_id[s][f])/100 for f in fields] for s in paired])
    if not np.isfinite(targets).all() or np.any((targets<0)|(targets>1)):raise ValueError('Every original observed target must be retained without imputation')
    rows=np.asarray([ids.tolist().index(s) for s in paired]);common=sorted(set(rna['gene_ids'].tolist())&set(reference['gene_ids'].tolist()))
    if not common:raise ValueError('Positive exact shared gene support required')
    rna_columns={s:i for i,s in enumerate(rna['gene_ids'])};ref_columns={s:i for i,s in enumerate(reference['gene_ids'])}
    rc=np.asarray([rna_columns[g] for g in common]);fc=np.asarray([ref_columns[g] for g in common])
    x=reference['counts'][:,fc].astype(float);totals=np.asarray(x.sum(axis=1)).ravel()
    if np.any(totals<=0) or np.any(np.asarray(rna['counts'][rows][:,rc].sum(axis=1)).ravel()<=0):
        raise ValueError('Every input library needs positive measured common-gene support')
    normalized=x.multiply((1/totals)[:,None]).tocsr();classes=np.asarray([components.index(labels[str(s)]) for s in ref_ids])
    phi=np.column_stack([np.asarray(normalized[classes==k].mean(axis=0)).ravel() for k in range(len(components))])
    phi=np.maximum(phi,signature_floor);phi/=phi.sum(axis=0)
    axes={'sample_ids':np.asarray(paired),'gene_ids':rna['gene_ids'],'reference_sample_ids':ref_ids,
          'reference_gene_ids':reference['gene_ids'],'reference_components':classes,'component_names':np.asarray(components),
          'observed_flow':targets,'target_names':np.asarray(plan['targets']),'source_rna_rows':rows}
    signature={'common_gene_ids':np.asarray(common),'rna_common_columns':rc,'reference_common_columns':fc,'reference_signature':phi}
    return rna['counts'][rows].tocsr(),reference['counts'].tocsr(),axes,signature,roles
