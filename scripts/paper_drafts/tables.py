"""Editable TeX tables preserving saved estimands and numerical precision."""
import json,re,math
from pathlib import Path
from collections import defaultdict
from figures import rows,LABELS,NAMES,component_labels

def esc(x):
    s=str(x)
    return s.replace('\\',r'\textbackslash{}').replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#')

def fmt(v,n=2):
    if v is None or v=='':return '--'
    return f'{float(v):.{n}f}'

def pval(v):
    if v is None or v=='':return '--'
    x=float(v)
    if 0<x<.0001:
        mantissa,exponent=f'{x:.2e}'.split('e')
        return '$'+mantissa+r'\times10^{'+str(int(exponent))+'}$'
    return f'{x:.4f}'

def table(caption,label,heads,body,widths=None):
    spec=widths or ('l'+'r'*(len(heads)-1))
    env='tabularx' if 'X' in spec else 'tabular'
    arg=r'{\linewidth}' if env=='tabularx' else ''
    s=r'\begin{table}[!htb]\centering\small'+'\n'+r'\caption{'+caption+'}'+r'\label{'+label+'}\n'
    s+=r'\begin{'+env+'}'+arg+'{'+spec+'}'+r'\toprule'+'\n'+' & '.join(heads)+r'\\\midrule'+'\n'
    s+='\n'.join(' & '.join(str(x) for x in row)+r'\\' for row in body)
    return s+'\n'+r'\bottomrule\end{'+env+'}'+r'\end{table}'+'\n'

def main_comparison(records):
    """ICLR main comparison with an equal-dataset mean before display rounding."""
    datasets=['gse220605','baron','kang']
    methods=list(dict.fromkeys(r['method'] for r in records if r['dataset'] in datasets))
    values={}
    for method in methods:
        scores=[100*float(next(r['RMSE'] for r in records if r['method']==method and r['dataset']==dataset)) for dataset in datasets]
        values[method]=scores+[math.fsum(scores)/len(datasets)]
    ranks=[sorted(set(values[m][column] for m in methods))[:2] for column in range(4)]
    body=[]
    for method in methods:
        cells=[]
        for column,value in enumerate(values[method]):
            text=fmt(value)
            if value==ranks[column][0]:text=r'\textbf{'+text+'}'
            elif len(ranks[column])>1 and value==ranks[column][1]:text=r'\underline{'+text+'}'
            cells.append(text)
        body.append([esc(method),*cells])
    caption=(r'Main benchmark comparison. Absolute RMSE $\times100$; smaller is better. '
             r'Avg. is the unweighted arithmetic mean of the three dataset errors, computed before rounding. '
             r'Bold and underline mark the best and second-best estimates in each column. '
             r'GSE220605 uses calibrated nominal cell fractions; Baron and Kang use selected-panel RNA contributions.')
    return table(caption,'tab:main',['Method',*[NAMES[d] for d in datasets],'Avg.'],body)


def write(data,folder,source):
    folder.mkdir(exist_ok=True)
    def put(name,s):(folder/(name+'.tex')).write_text(s,encoding='utf-8')
    main=rows(data,'main-results');methods=list(dict.fromkeys(r['method'] for r in main))
    for name,ds in [('main',['gse220605','baron','kang']),('cellbench',['cellbench'])]:
        body=[]
        for m in methods:
            vals=[]
            for d in ds:
                r=next(r for r in main if r['method']==m and r['dataset']==d);v=fmt(r['RMSE_x100'])
                if r['initialization_SD']:v+=r' $\pm$ '+fmt(100*float(r['initialization_SD']))
                if float(r['RMSE'])==min(float(x['RMSE']) for x in main if x['dataset']==d):v=r'\textbf{'+v+'}'
                vals.append(v)
            body.append([esc(m),*vals])
        cap=(r'Main benchmark comparison. Absolute RMSE $\times100$; smaller is better. Bold marks the lowest dataset estimate. DSSC reports the mean $\pm$ initialization SD over three final starts; other rows retain their original adopted estimates. GSE220605 uses calibrated nominal cell fractions; Baron and Kang use selected-panel RNA contributions.' if name=='main' else r'Complete CellBench comparison on nominal RNA-mass fractions. Absolute RMSE $\times100$ over the original eight folds. DSSC summarizes three final initializations; the remaining rows are the original adopted estimates.')
        put(name,table(cap,'tab:'+name,['Method']+[NAMES[d] for d in ds],body))
    put('protocol',table('Datasets, independent units and original evaluation roles. Composition labels used for technical training calibration remain outside the held-out composition.','tab:protocol',['Dataset','Types / units','Reference and query roles'],[
        ['GSE220605','6 / 6 recipes',r'18 pure libraries; hold out all 3 libraries of one recipe; train-only yield calibration on the other 15 mixture libraries. Nominal cell fractions.'],
        ['Baron','6 / 4 donors','Whole-query-donor exclusion; 500 training-selected genes. Observed panel-RNA contributions.'],
        ['Kang','6 / 8 donors','16 donor--condition pools; whole-donor exclusion in both conditions; condition-matched references. Observed panel-RNA contributions.'],
        ['CellBench','3 / 8 folds','Two platforms, four held RNA amounts; pure references and balanced training mixtures at remaining amounts. Nominal RNA mass.']
        ],r'lp{.17\linewidth}X'))
    put('budgets',table('Information and selection budgets. Biological query composition labels are withheld throughout. Technical calibration and supervised blood readout labels retain their designated training roles.','tab:budgets',['Methods','Learned / selected from references','Query input'],[
        ['GPGA','Four programs; exposure priors; three source-only starts; three query starts.','Individual biological queries; original technical rows.'],
        ['EMixed-RNA','Original probability model and fixed recorded settings.','Original native interface.'],
        ['DWLS (two views)','Author weighting; pooled counts or mean CPM.','Original native interface.'],
        ['RNA-Sieve','Reference expression uncertainty; recorded author settings.','Original native interface.'],
        ['BLEND (two solvers)','Default mixSQP / EM-MAP; documented panel filtering and RNA mapping.','Native query batch where required.'],
        ['BayesPrism','Cell-state allocation and documented update/readout.','Original native interface.'],
        ['DSSC','Source-only paper PCC; original grid and three final starts.','Singleton + 32 source-derived inputs; native technical batch; 25-query state batch.'],
        ['Frozen encoders','Checkpoint fixed; reference-donor selection of view and linear/RBF head.','Aligned aggregate profile; original technical calibration.']
        ],r'p{.17\linewidth}p{.39\linewidth}X'))
    old=(source/'docs/paper/iclr/sections/appendix.tex').read_text(encoding='utf-8')
    block=old.split('Checkpoint/readout & Kang')[1].split(r'\bottomrule')[0]
    body=[]
    for line in block.splitlines():
        if '&' not in line:continue
        cells=line.split(r'\\')[0].strip().split('&')
        if len(cells)!=5:continue
        try:vals=[fmt(float(x.strip())*100) for x in cells[1:]]
        except ValueError:continue
        body.append([cells[0].strip(),vals[3],vals[1],vals[0],vals[2]])
    assert len(body)==11
    put('foundation',table(r'Complete pretrained-encoder readouts. Absolute RMSE $\times100$. Each row identifies the checkpoint and readout used across all datasets. LoRA and pseudomixture training use reference-derived labels; CellBench remains supplementary.','tab:foundation',['Checkpoint / readout','GSE220605','Baron','Kang','CellBench'],body))
    cap=rows(data,'capacity');group=rows(data,'grouping-controls');rnd=json.loads((data/'random-points.json').read_text());body=[]
    for d in ['gse220605','baron','kang','cellbench']:
        for m in [1,2,4,8,16]:
            r=next(r for r in cap if r['dataset']==d and int(r['M'])==m)
            rs=[r for r in rnd if r['dataset']==d and r['M']==m];ok=[float(r['RMSE'])*100 for r in rs if r.get('RMSE') is not None]
            med=sorted(ok)[len(ok)//2] if len(ok)==5 else None
            body.append([NAMES[d] if m==1 else '',str(m),fmt(r['RMSE_x100']),fmt(med),f'[{fmt(min(ok))}, {fmt(max(ok))}]' if ok else '--',str(sum(r.get('qualified_units',0)==r.get('units',-1) for r in rs))+'/5'])
    s=''
    for j in range(2):
        s+=table(r'Capacity and random grouping, part '+str(j+1)+r'. Absolute RMSE $\times100$. Random values use all five partition seeds; the qualification column counts complete settings. Unavailable aggregates remain missing.','tab:ablation-'+str(j),['Dataset','M','Count','Random median','Random range','Complete'],body[j*10:(j+1)*10])
        s+=('\nGSE220605 and Baron prefer different capacities under the same fitting rule. GSE220605 benefits from eight groups, whereas the lowest tested Baron error occurs at four. The random median and range retain all five size-matched partitions at each capacity.\n' if j==0 else '\nKang improves strongly from one to two programs and then varies over the larger capacities. CellBench retains complete count-model results through four programs. The qualification column also preserves its incomplete random eight- and sixteen-program settings.\n')
    small=[[NAMES[d]]+[fmt(next(r['RMSE_x100'] for r in group if r['dataset']==d and r['grouping']==g)) for g in ['common-log','type-log']] for d in ['gse220605','baron','kang','cellbench']]
    s+=table(r'Log-based grouping controls at four programs. Absolute RMSE $\times100$ under the same query estimator.','tab:grouping',['Dataset','Common log','Type-specific log'],small);put('ablation',s)
    areas=json.loads((data/'state-full-range-areas.json').read_text())
    put('state-areas',table('Complete measured-state summary. Areas are trapezoid integrals over strength $[0,1]$. MSE and $L_1$ distances are unscaled absolute quantities. All rows retain eight donors and 200 queries.','tab:state-areas',['Method','MSE area',r'$L_1$ area','Qualified'],[[esc(LABELS.get(r['method'],r['method'])),fmt(r['MSE_area'],6),fmt(r['L1_drift_area'],6),str(r['stationary_queries'])+'/200'] for r in areas]))
    fun=rows(data,'functional-programs');cases=list(dict.fromkeys((r['dataset'],r['case_id']) for r in fun));body=[]
    for d,c in cases:
        rr=[r for r in fun if r['dataset']==d and r['case_id']==c];sizes=[next(r['program_panel_genes'] for r in rr if int(r['program'])==m) for m in range(4)]
        body.append([NAMES[d]+' '+esc(c),' / '.join(sizes),str(sum(int(r['ORA_q_le_005']) for r in rr)),str(sum(int(r['both_q_le_005']) for r in rr))])
    s=''
    for j in range(2):
        s+=table(r'Functional summary by reference case, part '+str(j+1)+r'. Hit counts sum term--program entries across GO, Reactome and KEGG. Both requires ordinary and matched $q\leq.05$.','tab:function-'+str(j),['Case','Program sizes','Ordinary','Both'],body[j*10:(j+1)*10])
        s+=('\nThe Kang exclusions can produce strongly unequal program sizes, including small groups of coordinated genes. The hit columns count term--program entries rather than independent pathways. Database-specific backgrounds and full zero-hit entries are retained in the source data.\n' if j==0 else '\nAll four Baron exclusions have ordinary hits but no jointly supported matched term. Two Kang exclusions also lack matched support. These cases remain in the denominator alongside supported cases, preserving the complete reference-fit family.\n')
    put('function-cases',s)
    cost=rows(data,'efficiency-matched-DSSC')
    put('cost',table(r'Matched full timing and memory. Cold: three fresh processes; conditional batch: five refits. Mean $\pm$ SD in seconds. RSS is cold sampled peak process-tree MiB. Original CPU allocation and native workloads are described in the text.','tab:cost',['Dataset / method','Cold s','Batch s','RSS MiB'],[[NAMES[r['dataset']]+' / '+r['method'],fmt(r['cold_mean_seconds'],3)+r' $\pm$ '+fmt(r['cold_sd_seconds'],3),fmt(r['conditional_query_mean_seconds'],3)+r' $\pm$ '+fmt(r['conditional_query_sd_seconds'],3),fmt(float(r['cold_peak_process_tree_RSS_bytes'])/2**20)] for r in cost]))
    ledger=rows(data,'efficiency-original-ledger');s=''
    for d in ['kang','baron']:
        rr=[r for r in ledger if r['dataset']==d]
        for start in range(0,len(rr),11):
            chunk=rr[start:start+11]
            body=[[esc(r['method']),fmt(r.get('cold_full_pipeline_seconds_median'),3),fmt(r.get('warm_query_seconds_median'),3),fmt(float(r['sampled_process_tree_peak_RSS_bytes'])/2**20) if r.get('sampled_process_tree_peak_RSS_bytes') else '--',esc(r['complete'])] for r in chunk]
            s+=table(NAMES[d]+' original resource ledger, methods '+str(start+1)+'--'+str(start+len(chunk))+'. Medians in seconds; sampled process-tree RSS in MiB. This is the earlier resource configuration, separate from the matched GPGA/DSSC study.','tab:ledger-'+d+str(start),['Recorded method','Cold s','Warm s','RSS MiB','Complete'],body)
            notes={('kang',0):'The Kang ledger includes statistical solvers, pretrained encoders and recorded adaptations. An incomplete EPIC-variance entry has no successful-subset timing. The full archive retains its failure record and original repetition ranges.',('kang',11):'Additional Kang encoder routes have distinct cold setup costs. Views sharing one extraction stage retain that full pipeline cost in each row and are not summed as independent runs. GPU memory is retained where measured.',('baron',0):'The Baron ledger uses its original pancreatic donor workload. GPGA appears under the internal shared-count configuration name. These earlier median timings retain a different resource scope from the later matched mean-and-SD measurements.',('baron',11):'The remaining Baron routes include frozen and adapted encoders and both BLEND interfaces. Cold and warm stages keep their original charging boundaries. Repetition ranges, sampled memory and serial throughput are available in the ledger TSV.'}
            s+='\n'+notes[(d,start)]+'\n'
    put('cost-original',s)
    # Primary application endpoints for every originally eligible method.
    primary=[]
    for scope,n in [('blood-full',156),('pancreas-core',77),('pancreas-full',77)]:
        for record in json.loads((data/('applications-DSSC-'+scope+'.json')).read_text()):
            if record['panel']!=1000 or record['n']!=n:continue
            row={k:json.dumps(v) if isinstance(v,dict) else v for k,v in record.items()}
            row['scope']=scope;primary.append(row)
    s=''
    for scope in ['pancreas-core','pancreas-full']:
        rr=[r for r in primary if r['scope']==scope]
        # Source exports use islet-* in some schema versions; select by scope suffix.
        if not rr:rr=[r for r in primary if r['scope'].endswith(scope.split('-')[-1]) and r.get('spearman')]
        body=[]
        for r in rr:
            stat=json.loads(r['spearman']) if r.get('spearman') else {};adj=json.loads(r['adjusted_spearman']) if r.get('adjusted_spearman') else {}
            body.append([esc(r['method']),str(r['n']),fmt(stat.get('r'),3),pval(stat.get('p')),fmt(adj.get('r'),3),str(r['eligible'])])
        s+=table(scope.replace('-',' ')+' primary panel: 1,000 genes. Correlations compare beta RNA contribution with HbA1c; adjustment uses age, BMI and sex. Eligibility and missing estimates are retained.','tab:'+scope,['Method','n',r'$\rho$','p',r'Adjusted $\rho$','Eligible'],body)
        s+=('\nThe six-type reference yields negative beta-RNA point associations for every listed method. GPGA and the count-model controls have similar strong associations, whereas native DSSC is weaker. The phenotype and adjustment covariates are excluded from expression fitting.\n' if scope=='pancreas-core' else '\nExpanding to fourteen types weakens the GPGA association and changes the ordering of several controls. These are the same 77 phenotyped donors as in the core analysis. The comparison therefore assesses reference design while holding the association cohort fixed.\n')
    rr=[r for r in primary if r['scope']=='blood-full' and r.get('endpoint') and r.get('OOF_flow_age')];body=[]
    for r in rr:
        stat=json.loads(r['OOF_flow_age']);con=json.loads(r['independent_flow_concordance']);body.append([esc(r['method']),r['endpoint'].replace('T cells CD8','CD8 T').replace('T cells','Total T').replace('NK cells','NK'),fmt(stat['r'],3),pval(stat.get('q_three_primary_endpoints')),fmt(con['r'],3)])
    for start in range(0,len(body),9):
        s+=table(r'Blood primary endpoints, part '+str(start//9+1)+'. All 156 donors receive held-out predictions. Pearson r and BH q refer to the predicted-flow age association; concordance is the Pearson predicted-versus-measured flow correlation.','tab:blood-'+str(start),['Method','Endpoint','Age r','q','Concordance'],body[start:start+9])
        notes=['GPGA recovers the three prespecified age directions. Count-pooled and NNLS-multi show different strengths across endpoints, illustrating that aggregate error does not determine every phenotype association. These are Pearson correlations of held-out predictions.','EMixed-RNA and native DSSC have different age and concordance patterns across gates. The strict PCC alias is identical to its native PCC output here. All age tests use the same three-endpoint correction family within method.','Code-PCC and strict code-PCC reproduce paper-PCC estimates in this setting. They remain for implementation completeness and do not multiply independent biological evidence. Each subject contributes one held-out prediction.']
        s+='\n'+notes[start//9]+'\n'
    for scope in ['core','full']:
        rr=json.loads((data/('applications-DSSC-pancreas-'+scope+'.json')).read_text());body=[]
        for r in rr:
            if r['n']==77 and r['method'] in ['GPGA','DSSC-paper-pcc']:
                body.append([esc(r['method']),str(r['panel']),fmt(r.get('spearman',{}).get('r'),3),fmt(r.get('adjusted_spearman',{}).get('r'),3),str(r['eligible'])])
        s+=table(r'Islet '+scope+' reference: full-cohort panel sensitivity. Eligible false marks a retained fixed-budget diagnostic rather than a qualified endpoint estimate.','tab:clinical-panel-'+scope,['Method','Genes',r'$\rho$',r'Adjusted $\rho$','Eligible'],body)
        s+=('\nAcross the three core panels, GPGA retains a negative association before and after adjustment. DSSC has weaker point associations in the same scope. Panel changes retain the original cohort and phenotype definition.\n' if scope=='core' else '\nWith the full reference, DSSC has more negative point associations at the two larger panels. GPGA\'s 500-gene fixed-budget entry retains its failed qualification flag. The complete archive also includes the original smaller cohort settings and optional selectors.\n')
    put('clinical',s)
    boot=json.loads((data/'blood-refit-bootstrap.json').read_text());paired=json.loads((data/'islet-paired-correlations.json').read_text())
    body=[[esc(r['control']),fmt(r['MSE_difference_first_minus_second'],6),'['+fmt(r['interval'][0],6)+', '+fmt(r['interval'][1],6)+']'] for r in boot['comparisons']]
    s=table(r'Paired blood readout-refit bootstrap. Difference is GPGA minus the control in out-of-fold MSE over eight flow targets; 2,000 subject resamples, RNA features fixed.','tab:blood-paired',['Control',r'$\Delta$MSE',r'95\% interval'],body)
    s+='\nEvery resample retains each subject\'s original fold and refits standardization and ridge coefficients. Multiple DSSC PCC aliases can have identical predictions; they describe the same result rather than independent biological comparisons.\n'
    body=[[r['reference_scope'],esc(r['control']),fmt(r['rho_difference_GPGA_minus_control'],3),'['+fmt(r['interval'][0],3)+', '+fmt(r['interval'][1],3)+']'] for r in paired]
    for start in range(0,len(body),10):
        s+=table(r'Paired islet correlation differences, part '+str(start//10+1)+'. GPGA minus control on the same 77 phenotyped donors; 2,000 subject resamples.','tab:islet-paired-'+str(start),['Scope','Control',r'$\Delta\rho$',r'95\% interval'],body[start:start+10])
        s+=('\nThe core-reference difference against DSSC is negative and its interval excludes zero. Differences against the count-model controls are small and include zero. Paired intervals use the same donors and outcome, conditional on fitted contributions.\n' if start==0 else '\nThe full-reference GPGA-minus-DSSC difference changes sign and its interval spans zero. The comparison retains this weaker result alongside the core result. Association strength is evaluated separately from cell-number accuracy.\n')
    put('clinical-paired',s)

def panels(folder,meta,data):
    def fig(name,caption,label):
        width=r'.90\linewidth' if folder.parent.name=='nature_draft' and name.startswith('scatter-') else r'\linewidth'
        return r'\begin{figure}[!htb]\centering\includegraphics[width='+width+']{'+name+r'.pdf}\caption{'+caption+r'}\label{'+label+r'}\end{figure}'+'\n'
    (folder/'state-donors.tex').write_text(fig('state-donors','Donor-specific absolute state-challenge error. Each point averages five original noise seeds for that donor and strength. Eight donors supply the independent replication; GPGA is teal and DSSC orange.','fig:state-donors')+'\nDonor curves expose heterogeneous state responses that are obscured by a mean curve. The same fixed type-level RNA truth applies at each strength. Every donor contributes five state levels and five noise seeds; changing expression therefore tests robustness of the estimator at a fixed mixture target.\n')
    s=''
    for d,scope,name in meta['reference_panels']:
        s+=fig(name,NAMES[d]+': absolute errors after reference-donor deletion under '+scope.replace('_',' ')+'. Bars start at zero and retain the original RNA-contribution target. DSSC uses its adopted initialization summary.','fig:'+name)
        s+='\n'+('Holding the original '+('eight immune donors' if d=='kang' else 'four pancreatic donors')+' fixed isolates the change in reference evidence. Every deletion refits the method with its original preprocessing and RNA mapping. The omitted identities expose heterogeneity among available reference sources.\n' if scope=='fixed_original_queries' else 'This '+NAMES[d]+' design removes the omitted reference donor\'s queries as well. Its absolute error therefore describes a changed query population. It complements the fixed-query estimand and remains separate in the archive.\n')
    s+=r'\FloatBarrier'+'\n'
    (folder/'reference-panels.tex').write_text(s)
    s='';td=rows(data,'per-type-errors');main=rows(data,'main-results')
    components=component_labels()
    types={'kang':'The six immune types include closely related T-cell and monocyte populations. Their source proportions and expression shifts differ, so a single macro error can conceal unequal type accuracy. The heatmap uses the original donor--condition weights and preserves the source type labels.',
    'baron':'The pancreatic task includes endocrine, ductal and activated-stellate populations. With four independent donors, a type-level error summarizes a small but clearly defined transfer test. Each donor is excluded completely from panel selection and reference construction.',
    'gse220605':'The physical mixtures span six cell lines with known nominal cell fractions. Yield calibration is fitted only on training compositions. Each scatter point retains its original composition and library role, and the error summary averages compositions before aggregating the dataset.',
    'cellbench':'The CellBench task mixes three lung cancer lines at known RNA masses across two platforms and four input amounts. Replicate libraries are nested within physical mixtures. Both platform and amount shifts contribute to the evaluated transfer, with all eight folds retained.'}
    for d in meta['diagnostic_datasets']:
        s+=r'\subsection{'+NAMES[d]+': type errors and predictions}\n'+types[d]+'\n'
        s+=fig('type-'+d,NAMES[d]+r' absolute type-specific RMSE $\times100$. Each row is a method and each column an original type. DSSC diagnostics use final initialization zero.','fig:type-'+d)
        own=[r for r in td if r['dataset']==d and r['method']=='shared_count4'];lo=min(own,key=lambda r:float(r['RMSE']));hi=max(own,key=lambda r:float(r['RMSE']))
        typename=lambda r:esc(components.get((d,r['type']),r['type'].replace('_',' ')))
        s+='\n'+r'\figref{fig:type-'+d+'} shows GPGA\'s type-specific RMSE $\\times100$ ranging from '+fmt(lo['RMSE_x100'])+' for '+typename(lo)+' to '+fmt(hi['RMSE_x100'])+' for '+typename(hi)+'. These differences complement the macro score. The color range is local to this dataset; cross-dataset comparisons use the absolute numeric values and original target definitions.\n'
        for part in [1,2]:
            s+=fig(f'scatter-{d}-{part}',NAMES[d]+' predicted-versus-true contributions, methods '+('1--6' if part==1 else '7--11')+'. Each point is one recorded query--type value. Dotted lines show equality; both axes use absolute fractions.','fig:scatter-'+d+str(part))
            score=next(r['RMSE_x100'] for r in main if r['dataset']==d and r['method']=='GPGA')
            s+=('\n'+r'\figref{fig:scatter-'+d+'1} compares GPGA, EMixed-RNA, both DWLS references, RNA-Sieve and BLEND default. GPGA\'s macro RMSE $\\times100$ is '+fmt(score)+'. Point density reflects the original query--type records, while the score retains composition and fold weights.\n' if part==1 else '\n'+r'\figref{fig:scatter-'+d+'2} adds BLEND EM-MAP, BayesPrism, DSSC and the frozen encoders on the same '+NAMES[d]+' targets. The diagonal supplies a common calibration reference. DSSC uses initialization zero here; the encoder rows retain their specified frozen readouts.\n')
    (folder/'diagnostic-panels.tex').write_text(s)
