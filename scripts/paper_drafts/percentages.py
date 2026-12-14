"""Percentage presentation of saved composition RMSE, without changing metrics."""
import json


def rmse_axis(axis):
    """Show numeric ticks; the axis label supplies the percentage unit."""
    from matplotlib.ticker import ScalarFormatter
    formatter=ScalarFormatter(useOffset=False)
    formatter.set_scientific(False)
    axis.set_major_formatter(formatter)


def render_rmse(archive, out):
    """Redraw retained RMSE panels from the immutable publication data archive."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from figures import COLORS, LABELS, NAMES, component_labels
    from revise_iclr import tsv

    plt.rcParams.update({'font.size':7.5,'axes.labelsize':7.5,'axes.titlesize':8,
        'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':6.7,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
        'svg.fonttype':'none','lines.linewidth':1.15,'axes.linewidth':.6})
    rendered=[]

    def save(fig, name):
        for extension in ['pdf','svg']:
            fig.savefig(out/(name+'.'+extension),bbox_inches='tight',pad_inches=.035)
        plt.close(fig)
        rendered.append(name)

    state=json.loads(archive.read('state-curves.json'))
    methods=['shared_count4','DSSC-paper-pcc','raw_free','shared_count_random4',
             'emixed-rna','dwls-author-python','rna-sieve','blend-default-full-rna','blend-emmap-full-rna']
    fig,axes=plt.subplots(1,2,figsize=(5.5,2.65))
    for j,method in enumerate(methods):
        records=[r for r in state if r['method']==method]
        for axis,key in zip(axes,['MSE','L1_drift']):
            values=[np.sqrt(r[key])*100 if key=='MSE' else r[key] for r in records]
            axis.plot([r['strength'] for r in records],values,marker='o',ms=2.3,
                      color=COLORS[j],ls='--' if j>4 else '-',label=LABELS[method])
    for axis,title,label in zip(axes,['a  Absolute composition error','b  Prediction drift'],['RMSE (%)','L₁ distance']):
        axis.set(title=title,xlabel='State strength ρ',ylabel=label,ylim=(0,None),xticks=[0,.25,.5,.75,1])
    rmse_axis(axes[0].yaxis)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False,handlelength=1.4,columnspacing=.8)
    fig.tight_layout(rect=[0,.17,1,1],pad=.5,w_pad=1)
    save(fig,'state')

    type_errors=tsv(archive.read('per-type-errors.tsv'))
    component_names=component_labels()
    for dataset in ['gse220605','baron','kang']:
        records=[r for r in type_errors if r['dataset']==dataset]
        names=list(dict.fromkeys(r['method'] for r in records))
        types=list(dict.fromkeys(r['type'] for r in records))
        matrix=np.array([[float(next(r['RMSE_x100'] for r in records if r['method']==m and r['type']==t)) for t in types] for m in names])
        fig,axis=plt.subplots(figsize=(5.5,2.9))
        image=axis.imshow(matrix,aspect='auto',cmap='YlGnBu')
        axis.set_yticks(range(len(names)),[LABELS.get(m,m) for m in names])
        axis.set_xticks(range(len(types)),[component_names.get((dataset,t),t.replace(' cells','').replace(' Monocytes',' mono').replace('_',' ')) for t in types],rotation=20,ha='right')
        axis.set_title(NAMES[dataset]+' — absolute type errors',loc='left')
        colorbar=fig.colorbar(image,ax=axis,pad=.02)
        colorbar.set_label('RMSE (%)')
        rmse_axis(colorbar.ax.yaxis)
        for i in range(len(names)):
            for j in range(len(types)):
                axis.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',fontsize=5.7,
                          color='white' if matrix[i,j]>.55*matrix.max() else '#222222')
        fig.tight_layout(pad=.5)
        save(fig,'type-'+dataset)

    references=tsv(archive.read('reference-absolute-errors.tsv'))
    method_colors={m:COLORS[j] for j,m in enumerate(methods)}
    for dataset in ['kang','baron']:
        for scope in ['fixed_original_queries','whole_cohort_deletion']:
            records=[r for r in references if r['dataset']==dataset and r['scope']==scope]
            if not records:continue
            names=list(dict.fromkeys(r['method'] for r in records))
            omitted=list(dict.fromkeys(r['omitted'] for r in records))
            fig,axis=plt.subplots(figsize=(5.5,2.25))
            positions=np.arange(len(omitted));width=.8/len(names)
            for j,method in enumerate(names):
                values=[100*float(next(r['RMSE'] for r in records if r['method']==method and r['omitted']==donor)) for donor in omitted]
                axis.bar(positions+(j-(len(names)-1)/2)*width,values,width,
                         color=method_colors.get(method,COLORS[j]),label=LABELS.get(method,method))
            axis.set_xticks(positions,omitted)
            axis.set(xlabel='Omitted reference donor',ylabel='RMSE (%)',
                     title=NAMES[dataset]+' — '+scope.replace('_',' '),ylim=(0,None))
            rmse_axis(axis.yaxis)
            axis.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.28))
            fig.tight_layout(rect=[0,.09,1,1],pad=.4)
            save(fig,'reference-'+dataset+'-'+scope)

    donors=json.loads(archive.read('state-donor-curves.json'))
    fig,axes=plt.subplots(2,4,figsize=(5.5,2.8))
    for axis,donor in zip(axes.flat,dict.fromkeys(r['donor'] for r in donors)):
        for method,color in [('shared_count4',COLORS[0]),('DSSC-paper-pcc',COLORS[1])]:
            records=[r for r in donors if r['donor']==donor and r['method']==method]
            axis.plot([r['strength'] for r in records],[100*np.sqrt(r['MSE']) for r in records],'-o',ms=2,color=color,label=LABELS[method])
        axis.set_title('Donor '+donor,loc='left')
        axis.set_xticks([0,.5,1]);axis.set_ylim(bottom=0)
        rmse_axis(axis.yaxis)
    fig.supxlabel('State strength ρ',fontsize=8,y=.07)
    fig.supylabel('RMSE (%)',fontsize=8)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.015),ncol=2,frameon=False)
    fig.tight_layout(rect=[.02,.16,1,1],pad=.5)
    save(fig,'state-donors')
    return rendered
