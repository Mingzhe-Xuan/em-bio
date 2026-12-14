"""Acceptance checks for the nine requested ICLR edits and their numerical evidence."""
import argparse
import ast
import csv
import io
import json
from pathlib import Path
import re
import statistics
import zipfile
from decimal import Decimal


def read_tex(path):
    text=path.read_text(encoding='utf-8')
    return re.sub(r'(?<!\\)((?:\\\\)*)%[^\n]*',r'\1',text)


def expand(folder, filename='draft.tex'):
    text=read_tex(folder/filename)
    return re.sub(r'\\input\{([^}]+)\}',lambda match:expand(folder,match[1]+'.tex'),text)


def check_main_comparison(folder, records):
    table=(folder/'tables/main.tex').read_text(encoding='utf-8')
    assert r'\begin{tabular}{lrrrr}' in table and ' & Avg.' in table
    assert 'computed before rounding' in table and 'second-best' in table
    displayed={}
    for line in table.splitlines():
        if ' & ' not in line or not line.rstrip().endswith(r'\\'):continue
        method,*cells=line.strip()[:-2].split(' & ')
        assert len(cells)==4 and method not in displayed
        parsed=[]
        for cell in cells:
            match=re.fullmatch(r'(?:(\\textbf|\\underline)\{(\d+\.\d{2})\}|(\d+\.\d{2}))',cell)
            assert match,(method,cell)
            parsed.append((match.group(2) or match.group(3),match.group(1)))
        displayed[method]=parsed
    methods={r['method'] for r in records if r['dataset'] in ['gse220605','baron','kang']}
    assert set(displayed)==methods and len(methods)==11
    for method,cells in displayed.items():
        scores=[Decimal(next(r['RMSE'] for r in records if r['method']==method and r['dataset']==dataset))*100 for dataset in ['gse220605','baron','kang']]
        expected=scores+[sum(scores)/Decimal(3)]
        assert [cell[0] for cell in cells]==[format(value,'.2f') for value in expected],method
    expected_pairs=[('GPGA','BayesPrism'),('GPGA','BLEND EM-MAP'),('RNA-Sieve','GPGA'),('GPGA','RNA-Sieve')]
    for column,(first,second) in enumerate(expected_pairs):
        assert {m for m,cells in displayed.items() if cells[column][1]==r'\textbf'}=={first}
        assert {m for m,cells in displayed.items() if cells[column][1]==r'\underline'}=={second}
    assert displayed['GPGA'][3][0]=='2.49' and displayed['RNA-Sieve'][3][0]=='3.46'
    results=(folder/'sections/results.tex').read_text(encoding='utf-8')
    assert 'average error' in results and '2.49' in results and '3.46' in results
    print('MAIN_TABLE_33_SCORES_11_DECIMAL_MEANS_AND_4_COLUMN_RANKS_PASS')


def check_sources(folder, figures_required=True):
    text=expand(folder)
    main,appendix=text.split(r'\appendix',1)
    sources='\n'.join(read_tex(f) for f in folder.rglob('*.tex') if 'build' not in f.parts)
    bib=(folder/'references.bib').read_text(encoding='utf-8')
    assert 'cellbench' not in (sources+bib).lower()
    assert '\\section{Evaluation Design}' not in text
    assert main.index('\\section{Results and Analysis}') < main.index('\\subsection{Setups}')
    assert '\\subsection{Evaluation Overview}' in appendix
    assert '\\label{eq:metric}' in appendix and '\\label{eq:metric}' not in main
    results=read_tex(folder/'sections/results.tex')
    ablation=results.split('\\subsection{The Partition',1)[1].split('\\subsection{Functional Enrichment',1)[0]
    assert 'Baron' in ablation and not re.search(r'GSE220605|Kang',ablation)
    assert 'sample standard deviation' in ablation and 'median' not in ablation
    assert '\\label{fig:state}' not in main and '\\label{fig:state}' in appendix
    assert '\\label{fig:efficiency}' not in main and appendix.count('\\label{fig:efficiency}')==1
    assert '\\subsection{Computation Depends on the Query Workload}' not in main
    assert '\\subsection{Computation Depends on the Query Workload}' in appendix
    assert main.count('\\begin{figure}')==4 and text.count('\\begin{figure}')==22
    assert '\\appref{app:cost}' in main
    assert '\\includegraphics[width=\\linewidth]{learning-additional.pdf}' in appendix
    islet=(folder/'sections/applications.tex').read_text().split('\\subsection{Islet',1)[1].split('\\subsection{Blood',1)[0]
    islet+=appendix.split('\\subsection{Islet',1)[1].split('\\subsection{Blood',1)[0]
    assert not re.search(r'DSSC|baseline|count-multi|count-pooled|NNLS|EMixed|paired',islet,re.I)
    assert '-0.464' in islet and '-0.116' in islet
    table=(folder/'tables/main.tex').read_text()
    assert not re.search(r'\\pm|standard deviation|initialization|three final|random',table,re.I)
    assert 'DSSC & 1.77 & 3.78 & 6.22' in table
    assert not re.search(r'RMSE\s*(?:\$?\\times\s*100|[×x]\s*100)',sources)
    assert r'RMSE (\%)' in table
    for name in ['ablation','foundation']:
        for line in (folder/f'tables/{name}.tex').read_text().splitlines():
            if ' & ' not in line or not line.endswith(r'\\'):continue
            cells=line[:-2].split(' & ')
            columns=range(2,5) if name=='ablation' and len(cells)==6 else range(1,len(cells))
            for column in columns:
                if re.search(r'\d+\.\d{2}',cells[column]):
                    assert re.fullmatch(r'\d+\.\d{2}',cells[column]),(name,cells[column])
    for filename in ['abstract','results','diagnostic-panels']:
        for line in (folder/f'sections/{filename}.tex').read_text().splitlines():
            is_error_prose=(filename=='abstract' or
                (filename=='results' and line.startswith(('GPGA has the lowest','Kang gives','The two tested','On Baron','The capacity curve'))) or
                (filename=='diagnostic-panels' and ('type-specific RMSE' in line or 'macro RMSE' in line)))
            if is_error_prose:
                assert not re.search(r'(?<![\d.])\d+\.\d{2}(?!\d|\.\d|\\%)',line),line
    if (folder/'source-data.zip').is_file():
        with zipfile.ZipFile(folder/'source-data.zip') as archive:
            records=list(csv.DictReader(io.StringIO(archive.read('main-results.tsv').decode()),delimiter='\t'))
        check_main_comparison(folder,records)
    functional=results.split('\\subsection{Functional Enrichment',1)[1]
    assert '\\label{fig:function}' not in main and '\\label{fig:function}' in appendix
    assert '(b) Recurrence' in appendix and 'source-allocation view' not in functional
    assert 'Cytoplasmic translation appears' not in functional and 'Cytoplasmic translation appears' in appendix
    assert 'program sizes 245, 78, 406 and 5 genes' in appendix
    assert '\\appref{app:function}' in functional
    assert 'Fourteen cases' in functional and 'four Baron cases' in functional
    conclusion=(folder/'sections/discussion.tex').read_text().strip()
    assert conclusion.startswith('\\section{Conclusion}\n')
    assert len([p for p in conclusion.split('\n\n') if p.strip()])==1
    assert '\\newcommand{\\appref}[1]{\\hyperref[#1]{Appendix~\\ref*{#1}}}' in text
    assert not re.search(r'in the appendix|are supplementary|see appendix',sources,re.I)
    labels=re.findall(r'\\label\{([^}]+)\}',text)
    assert len(labels)==len(set(labels)), 'Duplicate labels'
    references=re.findall(r'\\(?:ref\*?|eqref|appref|figref|tabref)\{([^}]+)\}',text)
    assert set(references)-{'#1'}<=set(labels), set(references)-{'#1'}-set(labels)
    appendix_refs=set(re.findall(r'\\appref\{(app:[^}]+)\}',text))
    for target in appendix_refs:
        assert re.search(r'\\(?:sub)?section\{[^}]+\}\s*\\label\{'+re.escape(target)+r'\}',appendix), target
    keys=re.findall(r'@\w+\{([^,]+)',bib)
    cited={key.strip() for block in re.findall(r'\\cite\w*\{([^}]+)\}',text) for key in block.split(',')}
    assert cited<=set(keys), cited-set(keys)
    assert len(keys)==len(set(keys))
    for environment in ['figure','table','equation']:
        assert text.count('\\begin{'+environment+'}')==text.count('\\end{'+environment+'}')
    assert all(ord(c)>=32 or c in '\n\r' for c in text)
    assert not re.search(r'\bTODO\b|\bTBD\b|NLL',text)
    if figures_required:
        for asset in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',text):
            assert (folder/'figure'/asset).is_file(),asset
    result={'source_requirements':9,'main_figures':main.count('\\begin{figure}'),
            'total_figures':text.count('\\begin{figure}'),'total_tables':text.count('\\begin{table}'),
            'named_appendix_targets':sorted(appendix_refs),'cited_keys':len(cited)}
    print('ICLR_SOURCE_REQUIREMENTS_PASS',json.dumps(result))
    return result


def check_data(folder, parent_archive):
    from revise_iclr import selection_values, tsv
    manifest=json.loads((folder/'evidence-manifest.json').read_text())
    selection=manifest['main_display_selection']
    with zipfile.ZipFile(parent_archive) as parent, zipfile.ZipFile(folder/'source-data.zip') as archive:
        values=selection_values(parent,selection)
        main=tsv(archive.read('main-results.tsv'))
        original=tsv(parent.read('main-results.tsv'))
        assert len(main)==33
        for record in main:
            dataset,method=record['dataset'],record['method']
            old=next(r for r in original if r['dataset']==dataset and r['method']==method)
            assert float(record['RMSE'])==(values[dataset] if method=='DSSC' else float(old['RMSE']))
        for member in archive.namelist():
            assert 'cellbench' not in member.lower() and b'cellbench' not in archive.read(member).lower(),member
        for scope in ['core','full']:
            records=json.loads(archive.read('applications-islet-'+scope+'.json'))
            expected=[r for r in json.loads(parent.read('applications-DSSC-pancreas-'+scope+'.json')) if r['method']=='GPGA']
            assert records==expected and all(r['method']=='GPGA' for r in records)
        assert not any('islet-paired' in n for n in archive.namelist())
        random=json.loads(parent.read('random-points.json'))
        for dataset in ['baron','gse220605','kang']:
            points=[float(r['RMSE'])*100 for r in random if r['dataset']==dataset and r['M']==4 and r.get('RMSE') is not None]
            audit=manifest['figure_audit'][dataset]
            assert audit['random_points']==points
            assert audit['random_mean']==statistics.mean(points)
            assert audit['random_sample_SD']==statistics.stdev(points)
            assert audit['random_scatter_collections']==0
        # All retained scalar values in other tabular exports equal their original rows.
        for name in archive.namelist():
            if name.endswith('.tsv') and name not in ['main-results.tsv']:
                old=tsv(parent.read(name)); new=tsv(archive.read(name))
                original_rows={tuple(sorted(r.items())) for r in old}
                assert all(tuple(sorted(r.items())) in original_rows for r in new),name
    print('ICLR_NUMERICAL_EVIDENCE_PASS')


def check_pdf(folder):
    import fitz
    pdf=fitz.open(folder/'draft.pdf')
    log=(folder/'build/draft.log').read_text(errors='replace')
    assert not re.search(r'Overfull \\[hv]box|undefined references|undefined citations|Missing character:|LaTeX Error:',log)
    aux=(folder/'build/draft.aux').read_text()
    labels={m.group(1):(m.group(2),int(m.group(3)),m.group(4),m.group(5)) for m in re.finditer(r'\\newlabel\{(app:[^}]+)\}\{\{([^}]+)\}\{(\d+)\}\{([^}]+)\}\{([^}]+)\}',aux)}
    expected=set(re.findall(r'\\appref\{(app:[^}]+)\}',expand(folder)))
    assert expected<=labels.keys()
    audit=[]; destinations=set(); all_text=''
    for number,page in enumerate(pdf,1):
        text=page.get_text();all_text+=text
        assert text.strip() and '\ufffd' not in text
        words=page.get_text('words')
        assert all(-1<=w[0]<=w[2]<=page.rect.width+1 and -1<=w[1]<=w[3]<=page.rect.height+1 for w in words)
        for link in page.get_links():
            if link['kind']==fitz.LINK_GOTO:
                assert 0<=link['page']<len(pdf)
                if 'nameddest' in link:destinations.add(link['nameddest'])
        audit.append({'page':number,'words':len(words),'text_bottom':max(w[3] for w in words),
                      'links':len(page.get_links()),'images':len(page.get_images())})
    assert 'cellbench' not in all_text.lower()
    assert not re.search(r'Appendix\s+\?\?|Evaluation Design|Jointly supported terms in the example',all_text)
    assert not re.search(r'Appendix\s+[A-Z](?:\.\d+)?\s*(?:\(|:)',all_text)
    assert not re.search(r'RMSE\s*[×x]\s*100',all_text)
    percent_figures=['learning','learning-additional','state','state-donors',
                    *['type-'+d for d in ['gse220605','baron','kang']],
                    *['reference-'+d+'-'+s for d in ['kang','baron'] for s in ['fixed_original_queries','whole_cohort_deletion']]]
    for name in percent_figures:
        with fitz.open(folder/'figure'/f'{name}.pdf') as figure:
            figure_text=''.join(page.get_text() for page in figure)
        assert 'RMSE (%)' in figure_text and not re.search(r'RMSE\s*[×x]\s*100',figure_text),name
        assert not re.search(r'\d+(?:\.\d+)?\s*%',figure_text),name
        assert figure_text.count('%')==figure_text.count('RMSE (%)'),name
    print('ICLR_PERCENTAGE_PROSE_TABLES_AND_11_FIGURES_PASS')
    # Inspect actual PDF GoTo annotations, not just TeX's successful reference pass.
    target_names=set()
    for xref in range(1,pdf.xref_length()):
        action_kind,action=pdf.xref_get_key(xref,'A')
        if action_kind=='dict' and '/S/GoTo' in action.replace(' ',''):
            match=re.search(r'/D\s*\(([^)]+)\)',action)
            if match:target_names.add(match.group(1))
    for target in expected:
        _, page_number,title,destination=labels[target]
        assert destination in target_names, (target,destination,'No live PDF GoTo action')
        target_page=pdf[page_number-1].get_text()
        normalized=lambda value:re.sub(r'[^a-z0-9]','',value.lower())
        assert normalized(title) in normalized(target_page),(target,page_number,title)
    result={'pages':len(pdf),'appendix_hyperlinks_verified':len(expected),'appendix_labels':labels,'pages_audit':audit}
    print('ICLR_PDF_TEXT_LINKS_LOG_PASS',len(pdf),'pages',len(expected),'appendix targets')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=Path('docs/paper/iclr_draft'))
    parser.add_argument('--parent-archive',type=Path)
    parser.add_argument('--pdf',action='store_true')
    parser.add_argument('--pending-figures',action='store_true')
    args=parser.parse_args()
    for script in Path(__file__).parent.glob('*.py'):
        ast.parse(script.read_text(encoding='utf-8'))
    check_sources(args.folder,not args.pending_figures)
    if args.parent_archive:check_data(args.folder,args.parent_archive)
    if args.pdf:check_pdf(args.folder)


if __name__=='__main__':
    main()
