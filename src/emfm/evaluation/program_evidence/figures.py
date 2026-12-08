"""Standard plotting of separately identified folds; no pooled program IDs."""
import csv
import json
import textwrap
from pathlib import Path
import numpy as np


def plot(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output)
    summaries = json.loads((output/'case_evidence.json').read_text())
    def read(name):
        with (output/(name+'.tsv')).open(encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f, delimiter='\t'))
    all_source, all_query, all_heldout, all_enrichment = [read(n) for n in (
        'source_response','query_amplitudes','heldout_response','enrichment_all')]
    files = []
    for index, case in enumerate(summaries):
        identity = case['dataset'], case['case_id']
        select = lambda rows: [r for r in rows if (r['dataset'],r['case_id']) == identity]
        source, query, heldout, terms = map(select, [all_source,all_query,all_heldout,all_enrichment])
        panels = [('Source allocation / RNA exposure', source, 'log2_relative_allocation',
                   lambda r:r['type']+' / '+r['source_donor']),
                  ('Fitted query program offset', query, 'log2_amplitude', lambda r:'query')]
        if heldout:
            panels.append(('Held-out paired relative panel RNA response', heldout,
                           'log2_relative_panel_response', lambda r:r['type']))
        for panel, rows, key, column in panels:
            columns = list(dict.fromkeys(column(r) for r in rows))
            values = np.full((len(case['program_sizes']),len(columns)), np.nan)
            for row in rows:
                if row[key] != '':
                    values[int(row['program']),columns.index(column(row))] = float(row[key])
            bound = max(float(np.nanmax(np.abs(values))) if np.isfinite(values).any() else 0., .1)
            fig, ax = plt.subplots(figsize=(max(5,len(columns)*.25),4.5))
            cmap = plt.get_cmap('RdBu_r').copy(); cmap.set_bad('lightgray')
            artist = ax.imshow(np.ma.masked_invalid(values), aspect='auto', cmap=cmap, vmin=-bound, vmax=bound)
            ax.set_xticks(np.arange(len(columns))); ax.set_xticklabels(columns,rotation=90,fontsize=7)
            ax.set_yticks(np.arange(len(values)))
            ax.set_yticklabels(['P'+str(m)+' (G='+str(n)+')' for m,n in enumerate(case['program_sizes'])])
            ax.set_title(case['dataset']+' / '+case['case_id']+'\n'+panel,fontsize=10)
            fig.colorbar(artist,ax=ax,label='log2 ratio; fold-specific scale; gray = undefined')
            fig.tight_layout()
            stem='case'+str(index)+'-'+key
            for ext in ('pdf','svg'):
                path=output/(stem+'.'+ext);fig.savefig(path);files.append(path.name)
            plt.close(fig)
        if terms:
            ordered = sorted(terms,key=lambda r:(float(r['q_ORA']),float(r['p_ORA']),r['database'],r['term']))
            display = list(dict.fromkeys((r['database'],r['term']) for r in ordered))[:12]
            values = np.zeros((len(case['program_sizes']),len(display)))
            for r in terms:
                term=r['database'],r['term']
                if term in display:
                    values[int(r['program']),display.index(term)]=-np.log10(max(float(r['q_ORA']),1e-300))
            matched=np.zeros_like(values)
            for r in terms:
                term=r['database'],r['term']
                if term in display:
                    matched[int(r['program']),display.index(term)]=-np.log10(max(float(r['q_expression_matched']),1e-300))
            fig,axes=plt.subplots(1,2,figsize=(14,max(6,len(display)*.55)),sharey=True,layout='constrained')
            upper=max(float(values.max()),float(matched.max()),1.)
            names=[textwrap.fill(d+' / '+t,width=64,break_long_words=False) for d,t in display]
            for ax,matrix,title in zip(axes,[values,matched],['Overrepresentation','Expression/detection-matched null']):
                artist=ax.imshow(matrix.T,aspect='auto',cmap='viridis',vmin=0,vmax=upper)
                ax.set_xticks(np.arange(len(values)));ax.set_xticklabels(['P'+str(i) for i in range(len(values))])
                ax.set_yticks(np.arange(len(display)));ax.set_yticklabels(names,fontsize=7)
                ax.set_title(title,fontsize=10)
            fig.suptitle(case['dataset']+' / '+case['case_id']+'\nTop 12 ORA terms for display only; full adjusted families retained',fontsize=10)
            fig.colorbar(artist,ax=axes,label='-log10 joint-family q; zero color does not establish absence of function')
            for ext in ('pdf','svg'):
                path=output/('case'+str(index)+'-enrichment.'+ext)
                fig.savefig(path,bbox_inches='tight',pad_inches=.15);files.append(path.name)
            plt.close(fig)
    return files
