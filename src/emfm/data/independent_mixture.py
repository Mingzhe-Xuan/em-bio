"""Source-only audit of independent bulk-mixture axes, units, and published truth."""

import csv
import gzip
import io
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

CELL_LINE_COMPONENTS=('Jurkat','THP1','BT474','MCF7','T47D','hMSC')


def cell_number_truth(sheets):
    if len(sheets)!=1 or sheets[0]['name']!='Composition':
        raise ValueError('Exact published Composition worksheet required')
    rows=sheets[0]['source_rows']
    header={'A1':'Cell type','B1':'Mixture','C1':'Tissue','D1':'Cell count',
            'E1':'Flow count','F1':'Single-cell RNA count'}
    if not rows or rows[0]!=header or len(rows)!=37:
        raise ValueError('Exact published six-source/six-mixture table with original headers required')
    values={};secondary={};cells=[]
    for row in rows[1:]:
        first=next(iter(row));match=re.fullmatch(r'[A-F](\d+)',first)
        if not match:raise ValueError('Original worksheet coordinates required')
        index=match.group(1)
        if set(row)!={c+index for c in 'ABCDEF'}:
            raise ValueError('Every original composition row must contain columns A-F exactly')
        component=row['A'+index];mixture=row['B'+index]
        if component not in CELL_LINE_COMPONENTS or mixture not in tuple('M'+str(i) for i in range(1,7)):
            raise ValueError('Exact source component and mixture names required')
        key=(mixture,component)
        if key in values:raise ValueError('Duplicate published mixture/source pair')
        numbers=np.asarray([float(row[c+index]) for c in 'DEF'])
        if not np.isfinite(numbers).all() or np.any(numbers<0) or np.any(numbers>1):
            raise ValueError('Finite source proportions in [0,1] required')
        values[key]=numbers[0];secondary[key]=numbers[1:];cells.append({'mixture':mixture,'component':component,'primary_cell': 'D'+index})
    mixtures=['M'+str(i) for i in range(1,7)]
    if set(values)!={(m,k) for m in mixtures for k in CELL_LINE_COMPONENTS}:
        raise ValueError('Complete six-source/six-mixture composition required')
    primary=np.asarray([[values[m,k] for k in CELL_LINE_COMPONENTS] for m in mixtures])
    if not np.allclose(primary.sum(axis=1),1,rtol=0,atol=1e-12):
        raise ValueError('Published primary cell counts must sum to one without normalization')
    alternatives=np.asarray([[secondary[m,k] for k in CELL_LINE_COMPONENTS] for m in mixtures])
    return {'component_order':list(CELL_LINE_COMPONENTS),'mixtures':mixtures,'primary_cell_number_fractions':primary,
            'source_flow_and_scrna_fractions':alternatives,'source_cells':cells,
            'scope':'Column D nominal cell-number proportions, not RNA fractions; E/F retained verbatim as different measurement targets'}


def independent_sample_axes(sample_ids, truth):
    sample_ids=np.asarray(sample_ids,dtype=str)
    if len(sample_ids)!=36 or len(set(sample_ids))!=36:raise ValueError('Exactly 36 unique source libraries required')
    aliases={'Thp1':'THP1',**{k:k for k in CELL_LINE_COMPONENTS if k!='THP1'}}
    labels=[];components=[];groups=[];repeats=[]
    for sample in sample_ids:
        pure=re.fullmatch(r'(.+)_([123])',sample);mixed=re.fullmatch(r'Mix([1-6])_([abc])',sample)
        if pure and pure.group(1) in aliases:
            k=CELL_LINE_COMPONENTS.index(aliases[pure.group(1)])
            labels.append(np.eye(6)[k]);components.append(k);groups.append('pure:'+CELL_LINE_COMPONENTS[k]);repeats.append(pure.group(2))
        elif mixed:
            m='M'+mixed.group(1);k=truth['mixtures'].index(m)
            labels.append(truth['primary_cell_number_fractions'][k]);components.append(-1);groups.append(m);repeats.append(mixed.group(2))
        else:raise ValueError('Unrecognized exact independent sample name: '+sample)
    labels=np.asarray(labels);components=np.asarray(components);groups=np.asarray(groups)
    if any(np.sum(components==k)!=3 for k in range(6)) or any(np.sum(groups==m)!=3 for m in truth['mixtures']):
        raise ValueError('Exactly three libraries per pure source and real mixture required')
    folds={m:{'reference':np.flatnonzero(components>=0),'training_mixture':np.flatnonzero((components<0)&(groups!=m)),
              'evaluation':np.flatnonzero(groups==m)} for m in truth['mixtures']}
    return {'labels':labels,'pure_components':components,'groups':groups,'repeats':np.asarray(repeats),'folds':folds}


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
