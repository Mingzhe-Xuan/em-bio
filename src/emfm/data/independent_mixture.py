"""Source-only audit of independent bulk-mixture axes, units, and published truth."""

import csv
import gzip
import io
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np


def read_expression_csv(payload):
    with gzip.open(io.BytesIO(payload),'rt',encoding='utf-8-sig',newline='') as handle:
        reader=csv.reader(handle);header=next(reader)
        samples=header[1:]
        if not samples or any(not x for x in samples) or len(set(samples))!=len(samples):
            raise ValueError('Unique complete expression sample headers required')
        genes=[];rows=[]
        for number,row in enumerate(reader,2):
            if len(row)!=len(header) or not row[0]:
                raise ValueError('Exact expression CSV row width and gene ID required at '+str(number))
            values=np.asarray(row[1:],dtype=float)
            if not np.isfinite(values).all() or np.any(values<0):
                raise ValueError('Finite nonnegative expression required')
            genes.append(row[0]);rows.append(values)
    if not genes or len(set(genes))!=len(genes):
        raise ValueError('Unique nonempty source gene IDs required')
    values=np.asarray(rows)
    if np.any(values.sum(axis=0)<=0):
        raise ValueError('Every source sample needs positive expression')
    return np.asarray(genes,dtype=str),np.asarray(samples,dtype=str),values.T


def read_soft_samples(payload):
    text=gzip.decompress(payload).decode('utf-8');records={};current=None
    for line in text.splitlines():
        if line.startswith('^SAMPLE = '):
            current=line.split(' = ',1)[1]
            if current in records:raise ValueError('Duplicate GEO sample accession')
            records[current]={}
        elif line.startswith('^'):current=None
        elif current is not None and line.startswith('!Sample_') and ' = ' in line:
            key,value=line.split(' = ',1);records[current].setdefault(key[1:],[]).append(value)
    if not records or any(len(r.get('Sample_title',[]))!=1 for r in records.values()):
        raise ValueError('Complete uniquely titled GEO samples required')
    return records


def read_published_xlsx(payload):
    ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
        'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
    sheets=[]
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        shared=[]
        if 'xl/sharedStrings.xml' in archive.namelist():
            root=ET.fromstring(archive.read('xl/sharedStrings.xml'))
            shared=[''.join(x.itertext()) for x in root.findall('m:si',ns)]
        relationships=ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
        targets={x.attrib['Id']:x.attrib['Target'] for x in relationships}
        workbook=ET.fromstring(archive.read('xl/workbook.xml'))
        for sheet in workbook.findall('m:sheets/m:sheet',ns):
            target=targets[sheet.attrib['{'+ns['r']+'}id']]
            member=posixpath.normpath(posixpath.join('xl',target)) if not target.startswith('/') else target.lstrip('/')
            if not member.startswith('xl/worksheets/') or not member.endswith('.xml'):
                raise ValueError('Worksheet target outside published workbook')
            root=ET.fromstring(archive.read(member));rows=[]
            for row in root.findall('m:sheetData/m:row',ns):
                cells={}
                for cell in row.findall('m:c',ns):
                    v=cell.find('m:v',ns);kind=cell.attrib.get('t')
                    value=v.text if v is not None else None
                    if kind=='s' and value is not None:value=shared[int(value)]
                    elif kind=='inlineStr':value=''.join(t.text or '' for t in cell.findall('.//m:t',ns))
                    if value is not None:cells[cell.attrib['r']]=value
                if cells:rows.append(cells)
            sheets.append({'name':sheet.attrib['name'],'member':member,'source_rows':rows})
    if not sheets or not any(s['source_rows'] for s in sheets):
        raise ValueError('Nonempty original published table required')
    return sheets


def audit_expression(genes,samples,values,metadata):
    title_map={}
    for accession,item in metadata.items():
        title=item['Sample_title'][0]
        if title in title_map:raise ValueError('GEO titles must identify samples uniquely')
        title_map[title]=accession
    exact={s:title_map[str(s)] for s in samples if str(s) in title_map}
    if len(samples)!=len(metadata) or len(exact)!=len(samples):
        raise ValueError('Every expression column must match one exact GEO title')
    return {'samples':len(samples),'genes':len(genes),'expression_shape':list(values.shape),
        'exact_sample_title_to_geo_accession':exact,
        'integer_valued':bool(np.all(values==np.rint(values))),
        'minimum':float(values.min()),'maximum':float(values.max()),
        'sample_expression_totals':values.sum(axis=1).tolist(),
        'ensembl_gene_ids':sum(bool(re.fullmatch(r'ENSG\d+(\.\d+)?',str(x))) for x in genes),
        'scope':'Bulk expression representation not assumed to be raw UMI; units must be resolved from source processing metadata; published cell-number proportions are not RNA fractions'}
