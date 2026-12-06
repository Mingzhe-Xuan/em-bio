"""Stream explicit gene-by-cell TSV channels; never fill unmatched genes."""
import csv
import hashlib
import numpy as np


def _rows(path):
    stream=open(path,encoding='utf-8',newline='');reader=csv.reader(stream,delimiter='\t')
    try:
        header=next(reader)
        first=next(reader)
        if len(first)==len(header):cells=header[1:];layout='leading_gene_id_header'
        elif len(first)==len(header)+1:cells=header;layout='cells_only_header'
        else:raise ValueError('TSV header/data width cannot define a gene-ID column')
        if not cells:raise ValueError('Nonempty cell header required')
        if any(not c for c in cells) or len(set(cells))!=len(cells):raise ValueError('Missing/duplicate cell barcode')
        from itertools import chain
    except StopIteration:
        stream.close();raise ValueError('Empty TSV header or data rows') from None
    except BaseException:stream.close();raise
    return stream,chain([first],reader),cells,layout


def audit_tsv_pair(new_path,total_path):
    new_stream,new_rows,new_cells,new_layout=_rows(new_path)
    try:total_stream,total_rows,total_cells,total_layout=_rows(total_path)
    except BaseException:new_stream.close();raise
    result={'format':'gene_by_cell_tsv_pair','cells':len(new_cells),'cell_axes_identical':new_cells==total_cells,
        'new_channel_name_is_provenance_claim':True,'new_cell_axis_duplicates':0,'total_cells':len(total_cells),
        'header_layouts':{'new':new_layout,'total':total_layout},
        'benchmark_ready':False,'annotation_provenance_verified':False,'independent_animals_verified':False,'labelling_calibration_verified':False}
    totals={name:{'sum':0.,'fractional_entries':0,'negative_entries':0,'nonfinite_entries':0,'rows':0,'zero_gene_libraries':0} for name in ('new','total')}
    libraries={'new':np.zeros(len(new_cells)),'total':np.zeros(len(total_cells))};gene_sets={'new':set(),'total':set()};digests={name:hashlib.sha256() for name in totals}
    duplicate={name:0 for name in totals};axes_identical=True;violations=0;max_excess=0.;compared=0
    def parse(row,name,ncells):
        if len(row)!=ncells+1 or not row[0]:raise ValueError('TSV width/gene-ID mismatch')
        gene=row[0]
        if gene in gene_sets[name]:duplicate[name]+=1
        gene_sets[name].add(gene);digests[name].update((gene+'\n').encode())
        values=np.asarray(row[1:],dtype=np.float64);good=np.isfinite(values)
        stats=totals[name];stats['rows']+=1;stats['nonfinite_entries']+=int(np.count_nonzero(~good))
        stats['negative_entries']+=int(np.count_nonzero(values[good]<0));stats['fractional_entries']+=int(np.count_nonzero(np.abs(values[good]-np.rint(values[good]))>1e-7))
        stats['sum']+=float(values[good].sum());libraries[name]+=np.where(good,values,0.)
        stats['zero_gene_libraries']+=int(np.all(good) and np.all(values==0))
        return gene,values
    try:
        from itertools import zip_longest
        for new_row,total_row in zip_longest(new_rows,total_rows):
            left=parse(new_row,'new',len(new_cells)) if new_row is not None else None
            right=parse(total_row,'total',len(total_cells)) if total_row is not None else None
            if left is None or right is None or left[0]!=right[0]:axes_identical=False;continue
            if new_cells==total_cells:
                difference=left[1]-right[1];good=np.isfinite(difference);compared+=1
                violations+=int(np.count_nonzero(difference[good]>1e-7))
                if np.any(good):max_excess=max(max_excess,float(difference[good].max()))
    finally:new_stream.close();total_stream.close()
    for name in totals:
        totals[name].update({'duplicate_gene_ids':duplicate[name],'gene_order_sha256':digests[name].hexdigest(),
            'zero_cell_libraries':int(np.count_nonzero(libraries[name]==0)),'nonnegative_finite':totals[name]['nonfinite_entries']==0 and totals[name]['negative_entries']==0})
        if totals[name]['rows']==0:raise ValueError('Empty TSV channel')
    valid=all(m['nonnegative_finite'] and m['duplicate_gene_ids']==0 for m in totals.values())
    checked=axes_identical and new_cells==total_cells
    result.update({'channels':totals,'gene_axes_identical_in_order':axes_identical,'numeric_axes_integrity_passed':valid and checked,
        'genes_only_in_new':len(gene_sets['new']-gene_sets['total']),'genes_only_in_total':len(gene_sets['total']-gene_sets['new']),
        'new_le_total':{'checked':checked,'compared_rows':compared,'violations':violations if checked else None,'max_excess':max_excess if checked else None,
            'passed':checked and valid and violations==0},'unmatched_values_filled_with_zero':False})
    return result
