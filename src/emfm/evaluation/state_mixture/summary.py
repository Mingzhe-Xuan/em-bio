"""Complete eight-donor state-RNA curves, false composition drift and areas."""
import json
from pathlib import Path
import numpy as np
from emfm.evaluation.fixed_rna_mechanism.study import summarize_donors
from emfm.evaluation.paired_analysis.study import write_json,write_rows


def grid_area(x,y):
    if list(x)!=[0,.25,.5,.75,1] or len(y)!=5:raise ValueError('Full fixed five-point state-RNA grid required')
    if any(v is None for v in y):return None
    a=np.asarray(y,float)
    if not np.isfinite(a).all():raise ValueError('Finite complete scalar curve required')
    return float(np.diff(np.asarray(x))@((a[1:]+a[:-1])/2))


def prediction_drift(rows,settings):
    expected={(d,rho,n,m) for d in settings['donors'] for rho in settings['strengths']
        for n in settings['noise_seeds'] for m in settings['methods']}
    indexed={}
    for row in rows:
        key=row['donor'],row['strength'],row['noise_seed'],row['method']
        if key in indexed:raise ValueError('Unique complete original donor/state/noise/method row required')
        indexed[key]=row
    if set(indexed)!=expected:raise ValueError('All original donor/state/noise/method rows including failures required')
    queries=[];curves=[]
    for donor in settings['donors']:
        anchor_truth=None;type_counts=None
        for rho in settings['strengths']:
            for noise in settings['noise_seeds']:
                for method in settings['methods']:
                    row=indexed[donor,rho,noise,method];zero=indexed[donor,0,noise,method]
                    truth=np.asarray(row['truth'],float)
                    if (truth.ndim!=1 or not len(truth) or not np.isfinite(truth).all() or np.any(truth<0)
                            or abs(truth.sum()-1)>1e-12):raise ValueError('Complete original type RNA truth required')
                    if anchor_truth is None:anchor_truth=truth;type_counts=row['actual_type_counts']
                    if not np.array_equal(truth,anchor_truth) or row['actual_type_counts']!=type_counts:
                        raise ValueError('Actual type RNA truth and integer quotas must remain fixed for every state')
                    good=row['qualified'] and zero['qualified'];value=None
                    if good:
                        q,p=[np.asarray(r['prediction'],float) for r in [row,zero]]
                        for a in [q,p]:
                            if a.shape!=truth.shape or not np.isfinite(a).all() or np.any(a<0) or abs(a.sum()-1)>1e-6:
                                raise ValueError('Full qualified prediction simplex required before drift analysis')
                        value=float(np.abs(q-p).sum())
                    queries.append({'donor':donor,'strength':rho,'noise_seed':noise,'method':method,
                        'qualified_pair':bool(good),'L1_prediction_change_from_own_zero':value,
                        'true_type_RNA_change':0.,'current_status':row['status'],'zero_status':zero['status']})
    for method in settings['methods']:
        for rho in settings['strengths']:
            selected=[r for r in queries if r['method']==method and r['strength']==rho]
            complete=all(r['qualified_pair'] for r in selected)
            value=float(np.mean([np.mean([r['L1_prediction_change_from_own_zero'] for r in selected if r['donor']==d])
                for d in settings['donors']])) if complete else None
            curves.append({'method':method,'strength':rho,'complete':complete,'expected_pairs':len(settings['donors'])*len(settings['noise_seeds']),
                'qualified_pairs':sum(r['qualified_pair'] for r in selected),'donor_macro_L1_drift':value,
                'successful_subset_score_produced':False})
    return curves,queries


def half_response_agreement(first,second,types,donor):
    a,b=np.asarray(first,float),np.asarray(second,float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=len(types) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Aligned finite independently measured gene-by-type response halves required')
    rows=[]
    for k,name in enumerate(types):
        variable=len(a)>1 and np.std(a[:,k])>0 and np.std(b[:,k])>0
        rows.append({'donor':donor,'type':name,'panel_genes':len(a),
            'gene_log2_response_Pearson':float(np.corrcoef(a[:,k],b[:,k])[0,1]) if variable else None,
            'sign_agreement_fraction_including_zero':float(np.mean(np.sign(a[:,k])==np.sign(b[:,k]))),
            'p_value_or_population_CI':None,'all_panel_genes_retained':True})
    return rows


def summarize_state_mixture(directories,settings,output):
    output=Path(output);summary=summarize_donors(directories,settings,output)
    rows=[];agreement=[]
    for directory in directories:
        folder=Path(directory);audit=json.loads((folder/'input-audit.json').read_text())
        if (not audit['response_half_not_used_for_generation'] or not audit['learned_programs_not_used_for_generation']
                or not all(s['disjoint'] for s in audit['independent_cell_split'])):
            raise ValueError('Disjoint actual measurement halves and independent generator required')
        donor=json.loads((folder/'summary.json').read_text())['donor']
        with np.load(folder/'generation-arrays.npz',allow_pickle=False) as z:
            agreement.extend(half_response_agreement(z['response_half_log2_direction'],z['validation_half_log2_direction'],audit['types'],donor))
        rows.extend(json.loads((folder/'query-results.json').read_text()))
    drift,query_drift=prediction_drift(rows,settings);write_json(output/'drift-curves.json',drift)
    write_json(output/'query-drift.json',query_drift);write_rows(output/'paired-response-agreement.tsv',agreement)
    curves=json.loads((output/'curves.json').read_text());areas=[]
    for method in settings['methods']:
        selected=sorted([r for r in curves if r['method']==method],key=lambda r:r['strength'])
        changes=sorted([r for r in drift if r['method']==method],key=lambda r:r['strength'])
        x=[r['strength'] for r in selected]
        areas.append({'method':method,'state_RNA_interval':[0,1],
            'integrated_MSE':grid_area(x,[r['RMSE']**2 if r['RMSE'] is not None else None for r in selected]),
            'integrated_excess_MSE_over_own_zero':grid_area(x,[r['MSE_increment_over_zero'] for r in selected]),
            'integrated_L1_prediction_drift':grid_area(x,[r['donor_macro_L1_drift'] for r in changes]),
            'all_five_points_required':True,'successful_subset_integral_produced':False})
    write_json(output/'full-range-areas.json',areas)
    summary.update(full_state_RNA_share_grid=[0,.25,.5,.75,1],all_original_query_type_RNA_quotas_verified_fixed=True,
        disjoint_response_half_not_used_for_generation=True,generator_does_not_use_learned_programs=True,
        response_agreement_is_descriptive_not_a_program_or_causal_validation=True,
        complete_drift_points=sum(r['complete'] for r in drift),full_range_areas=areas)
    write_json(output/'summary.json',summary);return summary


def plot_drift(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output);rows=json.loads((output/'drift-curves.json').read_text())
    fig,ax=plt.subplots(figsize=(7.6,4.7),layout='constrained')
    for method in dict.fromkeys(r['method'] for r in rows):
        selected=sorted([r for r in rows if r['method']==method],key=lambda r:r['strength'])
        ax.plot([r['strength'] for r in selected],[r['donor_macro_L1_drift'] if r['complete'] else np.nan for r in selected],
            marker='o',label=method,linewidth=1.3,markersize=4)
    ax.set_xlabel('Within-type stimulated-state RNA share (nominal)')
    ax.set_ylabel('Donor macro L1 prediction change from own zero')
    ax.set_title('True type RNA shares fixed; full 8-donor grid\nMissing pairs remain missing; noise draws are not independent donors',fontsize=10)
    ax.legend(fontsize=7);ax.grid(alpha=.2);ax.set_ylim(bottom=0)
    for extension in ['pdf','svg']:fig.savefig(output/('false-composition-drift.'+extension),bbox_inches='tight',pad_inches=.15)
    plt.close(fig)
