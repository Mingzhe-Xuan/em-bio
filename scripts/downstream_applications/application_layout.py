"""Application-focused vectors from frozen results, with complete supplement figures."""
import json
from pathlib import Path
import shutil


def render_applications(out, root, blood, core, publication, theme):
    import numpy as np
    import matplotlib.pyplot as plt
    from emfm.data.download import sha256_file
    from emfm.evaluation.downstream_applications.presentation import primary_gpga

    fit=root/'pancreas-core-fit-v1';done=json.loads((fit/'completed.json').read_text())
    assert done['complete'] and sha256_file(fit/'completed.json')==core['config.json']['parent_fit_sha256']
    for name,item in done['artifacts'].items():
        p=fit/name;assert p.stat().st_size==item['size'] and sha256_file(p)==item['sha256']
    metadata=json.loads((fit/'metadata.json').read_text())
    with np.load(fit/'panel-1000-predictions.npz',allow_pickle=False) as z:
        assert z['sample_ids'].tolist()==[r['sample_id'] for r in metadata]
        beta=z['GPGA'][:,z['type_names'].tolist().index('beta')]
        valid=z['GPGA__qualified'].copy()
    def number(value):
        if value is None or str(value).strip().lower() in ['', 'na', 'nan', 'null']:return np.nan
        return float(value)
    hba=np.asarray([number(r['hba1c']) for r in metadata]);keep=np.isfinite(hba)
    assert keep.sum()==77 and valid[keep].all()
    islet=primary_gpga(core['application-results.json'])
    names=['NK cells','T cells','T cells CD8']
    bloodrows=[primary_gpga(blood['application-results.json'],endpoint=name) for name in names]
    assert publication['primary']['islet']==islet
    assert publication['primary']['blood']==bloodrows
    previous=root/'application-figures-v2';old=json.loads((previous/'completed.json').read_text())
    if not old['complete']:raise ValueError('Complete original comparison figure producer required')
    for name,item in old['artifacts'].items():
        p=previous/name;assert p.stat().st_size==item['size'] and sha256_file(p)==item['sha256']
    teal,gray='#007F86','#666D78'
    def forest(ax,value,y,interval,color,label=None):
        low,high=interval
        ax.errorbar(value,y,xerr=np.asarray([[value-low],[high-value]]),fmt='o',
                    color=color,markersize=3.6,capsize=2,label=label)
    for style in ['nature','icml']:
        theme(style);plt.rcParams.update({'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8})
        folder=out/style;folder.mkdir()
        fig,axes=plt.subplots(1,3,figsize=(6.6,2.45))
        fig.subplots_adjust(left=.065,right=.987,bottom=.25,top=.87,wspace=.62)
        for letter,ax,title in zip('abc',axes,['Islet glycemic association','Immune-aging patterns','Flow concordance']):
            ax.set_title(title,fontsize=8.5,loc='left',pad=10)
            ax.text(-.19,1.09,letter,transform=ax.transAxes,fontsize=10,fontweight='bold')
        ax=axes[0]
        ax.scatter(hba[keep],beta[keep],s=12,color=teal,alpha=.7,linewidths=0)
        ax.set_xlabel(r'HbA1c (%)');ax.set_ylabel(r'$\beta$-cell RNA contribution')
        ax.set_ylim(0,1);ax.margins(x=.06)
        ax.text(.98,.98,r'$\rho='+f'{islet["spearman"]["r"]:.3f}'+r'$'+'\n'+r'$n=77$',transform=ax.transAxes,
                ha='right',va='top',fontsize=8)
        ax=axes[1]
        for j,row in enumerate(bloodrows):
            for offset,key,color,label in [(-.12,'measured_flow_age',gray,'Measured flow'),(.12,'OOF_flow_age',teal,'GPGA readout')]:
                stat=row[key];forest(ax,stat['r'],j+offset,stat['interval'],color,label if j==0 else None)
        ax.set_yticks(range(3),['NK','Total T','CD8 T']);ax.invert_yaxis()
        ax.axvline(0,color='.65',ls=':',lw=.65);ax.set_xlim(-.65,.65)
        ax.set_xlabel('Correlation with age')
        ax.legend(frameon=False,fontsize=7.3,loc='upper center',bbox_to_anchor=(.5,-.24),ncol=2,
                  columnspacing=.6,handletextpad=.4)
        ax=axes[2]
        for j,row in enumerate(bloodrows):
            stat=row['independent_flow_concordance'];forest(ax,stat['r'],j,stat['interval'],teal)
        ax.set_yticks(range(3),['NK','Total T','CD8 T']);ax.invert_yaxis()
        ax.axvline(0,color='.65',ls=':',lw=.65);ax.set_xlim(0,.8)
        ax.set_xlabel('Prediction vs. flow\n(Pearson correlation)')
        for ext in ['pdf','svg']:fig.savefig(folder/('figure6-applications.'+ext),bbox_inches='tight',pad_inches=.04)
        plt.close(fig)
        for source,target in [('islet-application','application-supp-islet'),('blood-application','application-supp-blood')]:
            for ext in ['pdf','svg']:shutil.copy2(previous/style/(source+'.'+ext),folder/(target+'.'+ext))
        # Galleries concatenate the exact final vectors, without replotting data.
        import fitz
        gallery=fitz.open()
        for name in ['figure6-applications','application-supp-islet','application-supp-blood']:
            with fitz.open(folder/(name+'.pdf')) as page:gallery.insert_pdf(page)
        gallery.save(out/(style+'-application-gallery.pdf'));gallery.close()
    return {'islet_fit':sha256_file(fit/'completed.json'),
            'original_comparison_figures':sha256_file(previous/'completed.json')}
