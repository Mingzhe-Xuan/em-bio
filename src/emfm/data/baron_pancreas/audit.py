"""Audit author-annotated human CSVs without inventing paired conditions."""
import csv
import gzip
import io
from pathlib import PurePosixPath
import tarfile
import numpy as np
import pandas as pd
from scipy import sparse


def audit_baron_archive(path,plan):
    matrices=[];frames=[];gene_axis=None;reports=[];seen=set()
    expected={s['accession']+'_human'+str(i+1)+'_umifm_counts':s for i,s in enumerate(plan['samples'])}
    if len(expected)!=4 or [s['donor'] for s in plan['samples']]!=['human1','human2','human3','human4']:raise ValueError('Exactly four explicitly mapped human donors required')
    with tarfile.open(path,'r:*') as archive:
        members=archive.getmembers()
        for member in members:
            stem=member.name.removesuffix('.gz').removesuffix('.csv')
            sample=expected.get(PurePosixPath(stem).name)
            if sample is None:continue
            if PurePosixPath(member.name).name!=member.name or not member.isfile() or member.size<=0 or sample['donor'] in seen:
                raise ValueError('Unique flat regular human source members required; no extraction or links')
            if not member.name.endswith(('.csv','.csv.gz')):raise ValueError('Explicit CSV or gzipped CSV members required')
            seen.add(sample['donor']);file=archive.extractfile(member)
            stream=gzip.GzipFile(fileobj=file) if member.name.endswith('.gz') else file
            with io.TextIOWrapper(stream,encoding='utf-8-sig',newline='') as text:
                header=next(csv.reader(text));genes=header[3:]
                canonical=['__emfm_source_id','__emfm_barcode','__emfm_type']
                if len(header)<4 or any(not g.strip() for g in genes) or len(genes)!=len(set(genes)) or set(genes)&set(canonical):raise ValueError('Three author metadata fields followed by unique nonempty gene names required')
                if gene_axis is None:gene_axis=genes
                elif genes!=gene_axis:raise ValueError('Exact ordered human gene axes required before conversion')
                dtype={g:np.float64 for g in genes};dtype.update({c:str for c in canonical})
                chunks=[];metadata=[];total=0
                for chunk in pd.read_csv(text,header=None,names=canonical+genes,dtype=dtype,keep_default_na=False,chunksize=plan['chunk_cells']):
                    values=chunk[genes].to_numpy(dtype=float)
                    if not np.isfinite(values).all() or np.any(values<0) or np.any(values!=np.floor(values)) or np.max(values,initial=0)>2**53-1:
                        raise ValueError('Finite nonnegative exactly representable integer UMI counts required')
                    if values.sum()>=np.iinfo(np.int64).max:raise ValueError('Count total exceeds safe integer matrix range')
                    integers=values.astype(np.int64);total+=int(integers.sum())
                    if total>=np.iinfo(np.int64).max:raise ValueError('Count total exceeds safe integer matrix range')
                    ids=chunk[canonical[0]].astype(str).str.strip()
                    if (ids=='').any():raise ValueError('Nonempty author source cell identifiers required')
                    chunks.append(sparse.csr_matrix(integers))
                    metadata.append(pd.DataFrame({'cell_id':sample['donor']+'|'+ids,'source_cell_id':ids,'barcode':chunk[canonical[1]].astype(str),
                        'cell_type':chunk[canonical[2]].astype(str).str.strip(),'donor':sample['donor'],'source_accession':sample['accession'],'condition':'unpaired_baseline'}))
                while text.read(65536):pass
            if not chunks:raise ValueError('Nonempty source cell matrix required')
            matrix=sparse.vstack(chunks,format='csr');frame=pd.concat(metadata,ignore_index=True)
            if frame['source_cell_id'].duplicated().any():raise ValueError('Distinct author cell IDs within each donor required')
            missing=frame['cell_type'].str.lower().isin(['','na','nan','none','null'])
            zero=np.asarray(matrix.sum(axis=1)).ravel()==0
            reports.append({'donor':sample['donor'],'accession':sample['accession'],'member':member.name,'cells':matrix.shape[0],
                'genes':matrix.shape[1],'nonzero_entries':matrix.nnz,'total_UMIs':total,'missing_type_cells':int(missing.sum()),'zero_library_cells':int(zero.sum()),
                'duplicate_barcodes_beyond_first':int(frame['barcode'].duplicated().sum()),'duplicate_barcodes_not_automatically_dropped':True,
                'type_counts':{str(k):int(v) for k,v in frame['cell_type'].value_counts().items()},'author_metadata_header':header[:3]})
            matrices.append(matrix);frames.append(frame)
    if seen!={s['donor'] for s in plan['samples']}:raise ValueError('All four frozen human samples must be present')
    metadata=pd.concat(frames,ignore_index=True);counts=sparse.vstack(matrices,format='csr')
    total=sum(r['total_UMIs'] for r in reports)
    if total>=np.iinfo(np.int64).max:raise ValueError('Combined count total exceeds safe integer matrix range')
    if metadata['cell_id'].duplicated().any():raise AssertionError('Donor-prefixed source IDs collided')
    support=pd.crosstab(metadata['cell_type'],metadata['donor']).reindex(columns=['human1','human2','human3','human4'],fill_value=0)
    eligible=support.index[(support>=plan['minimum_source_cells']).all(axis=1)].tolist()
    named=not all(str(x).replace('.','',1).isdigit() for x in metadata['cell_type'].unique())
    ready=all(r['missing_type_cells']==0 and r['zero_library_cells']==0 for r in reports) and named and len(eligible)>=2
    audit={'source_samples':reports,'donors':['human1','human2','human3','human4'],'cells':counts.shape[0],'genes':counts.shape[1],
        'nonzero_entries':counts.nnz,'total_UMIs':total,'all_counts_nonnegative_integers':True,'exact_gene_axis_shared':True,
        'source_labels_are_names_not_only_numeric_ids':named,'minimum_source_cells':plan['minimum_source_cells'],
        'type_support':{str(k):[int(x) for x in row] for k,row in support.iterrows()},'eligible_common_types':eligible,
        'ready_for_conditional_RNA_source_benchmark':ready,'all_source_cells_retained':True,'physical_bulk_truth':False,
        'external_type_ground_truth':False,'cell_number_calibration':False,'paired_conditions':False,
        'mouse_members_excluded_by_explicit_human_sample_mapping':True,'author_labels_not_reestimated':True}
    return counts,metadata,gene_axis,audit
