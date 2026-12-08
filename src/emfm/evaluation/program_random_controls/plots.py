"""Full seed curves and original failure denominators; no selection or inference."""
from pathlib import Path
import numpy as np


def plot_controls(points,reference,settings,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for dataset in settings['expected_units']:
        fig,axes=plt.subplots(1,2,figsize=(8.5,3.4),constrained_layout=True)
        for seed in settings['additional_random_seeds']:
            rows=sorted([r for r in points if r['dataset']==dataset and r['random_seed']==seed],key=lambda r:r['M'])
            axes[0].plot([r['M'] for r in rows],[r['RMSE'] if r['RMSE'] is not None else np.nan for r in rows],marker='o',lw=.9,label='random '+str(seed))
            axes[1].plot([r['M'] for r in rows],[r['qualified_units']/r['units'] for r in rows],marker='o',lw=.9)
        for method,color,style in [('learned','black','-'),('random','gray','--')]:
            rows=sorted([r for r in reference if r['dataset']==dataset and r['method']==method],key=lambda r:r['M'])
            axes[0].plot([r['M'] for r in rows],[r['RMSE'] if r['RMSE'] is not None else np.nan for r in rows],color=color,ls=style,lw=1.8,label='original '+method)
            axes[1].plot([r['M'] for r in rows],[r['qualified_units']/r['units'] for r in rows],color=color,ls=style,lw=1.8)
        axes[0].set_ylabel('Original task RMSE');axes[1].set_ylabel('Qualified original-unit fraction');axes[1].set_ylim(-.02,1.02)
        for ax in axes:
            ax.set_xscale('log',base=2);ax.set_xticks(settings['program_counts'],[str(x) for x in settings['program_counts']]);ax.set_xlabel('Program count M');ax.grid(alpha=.2)
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.1),ncol=4,fontsize=6)
        fig.suptitle(dataset+': five additional size-matched random partitions')
        for extension in ['pdf','svg']:fig.savefig(Path(output)/('random-controls-'+dataset+'.'+extension),bbox_inches='tight',pad_inches=.15)
        plt.close(fig)
