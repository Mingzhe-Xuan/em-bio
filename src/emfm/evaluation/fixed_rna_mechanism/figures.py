"""Separate scenario curves; missing qualification points are never imputed."""
import json
from pathlib import Path
import numpy as np


def plot_curves(output,*,x_label='Expression perturbation strength'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output)
    rows=json.loads((output/'curves.json').read_text())
    summary=json.loads((output/'summary.json').read_text())
    files=[]
    for scenario in dict.fromkeys(r['scenario'] for r in rows):
        selected=[r for r in rows if r['scenario']==scenario]
        fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
        for method in dict.fromkeys(r['method'] for r in selected):
            points=sorted([r for r in selected if r['method']==method],key=lambda r:r['strength'])
            x=[r['strength'] for r in points]
            for ax,key in zip(axes,['RMSE','MSE_increment_over_zero']):
                y=[r[key] if r[key] is not None else np.nan for r in points]
                ax.plot(x,y,marker='o',label=method,linewidth=1.3,markersize=4)
        axes[0].set_ylabel('Donor macro RMSE (RNA contribution)');axes[0].set_ylim(bottom=0)
        axes[1].set_ylabel('Paired MSE increment from own zero anchor');axes[1].axhline(0,color='gray',linewidth=.8)
        for ax in axes:
            ax.set_xlabel(x_label);ax.grid(alpha=.2)
        axes[0].legend(fontsize=7)
        fig.suptitle(scenario.replace('_',' ')+'\nComplete points require '+str(summary['independent_donors'])+
                     ' whole donors; missing points are failures; noise draws are not donors',fontsize=10)
        for extension in ['pdf','svg']:
            path=output/(scenario+'.'+extension);fig.savefig(path,bbox_inches='tight',pad_inches=.15);files.append(path.name)
        plt.close(fig)
    return files
