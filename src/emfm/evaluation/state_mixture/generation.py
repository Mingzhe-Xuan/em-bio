"""Split real measurements independently of programs; conserve state/type RNA."""
import hashlib
import numpy as np
from emfm.evaluation.fixed_rna_mechanism.generation import normalized_counts,allocate_counts,draw_counts,seed_for,weighted_kl


def split_profiles(matrix,metadata,fields,case,conditions,*,seed):
    if (matrix.shape[0]!=len(metadata) or len(conditions)!=2 or len(set(conditions))!=2
            or 'cell_position' not in metadata or metadata['cell_position'].duplicated().any()
            or metadata['cell_position'].isna().any()):
        raise ValueError('Original unique cell identities and both measured conditions required')
    positions=metadata['cell_position'].to_numpy()
    if not np.issubdtype(positions.dtype,np.integer) or np.any(positions<0):
        raise ValueError('Original nonnegative integer cell_position identities required')
    donors,states,types=[metadata[fields[k]].astype(str).to_numpy() for k in ['donor','condition','type']]
    genes=np.asarray(case['genes'])
    if (genes.ndim!=1 or not len(genes) or not np.issubdtype(genes.dtype,np.integer)
            or len(np.unique(genes))!=len(genes) or np.any(genes<0) or np.any(genes>=matrix.shape[1])):
        raise ValueError('Unchanged complete original gene panel required')
    values={};audit=[]
    for state in conditions:
        halves={'response':[],'validation':[]}
        for label in case['types']:
            rows=np.flatnonzero((donors==case['donor'])&(states==state)&(types==label))
            if len(rows)<2:raise ValueError('Two actual cells per donor/type/condition required; no redraw')
            ordered=sorted(rows,key=lambda i:hashlib.sha256('|'.join(map(str,(seed,case['donor'],state,label,int(positions[i])))).encode()).digest())
            assigned={'response':ordered[:len(rows)//2],'validation':ordered[len(rows)//2:]}
            if set(assigned['response'])&set(assigned['validation']):raise AssertionError('Cell halves overlap')
            for half,indices in assigned.items():
                x=matrix[indices][:,genes]
                data=x.data if hasattr(x,'tocsr') else np.asarray(x)
                if not np.isfinite(data).all() or np.any(data<0) or np.any(data!=np.rint(data)):
                    raise ValueError('Actual nonnegative integer RNA counts required')
                summed=np.asarray(x.sum(axis=0)).ravel().astype(np.int64)
                if summed.sum()<=0:raise ValueError('Each real cell half needs observed panel RNA; no redraw')
                halves[half].append(summed)
            audit.append({'donor':case['donor'],'condition':state,'type':label,
                'response_cell_positions':[int(positions[i]) for i in assigned['response']],
                'validation_cell_positions':[int(positions[i]) for i in assigned['validation']],
                'disjoint':True,'original_cell_support':len(rows)})
        for half,columns in halves.items():values[half+'_'+state]=np.column_stack(columns)
    return values,audit


def make_builder(split_counts,conditions,*,pseudocount):
    control=normalized_counts(split_counts['validation_'+conditions[0]],pseudocount)
    stimulated=normalized_counts(split_counts['validation_'+conditions[1]],pseudocount)
    response=[normalized_counts(split_counts['response_'+c],pseudocount) for c in conditions]
    if any(x.shape!=control.shape for x in [stimulated,*response]):raise ValueError('Aligned independent half profiles required')
    def build(reference,labels,original_control,original_stimulated,truth,total,strata,settings,identity):
        if settings['scenarios']!=['heldout_state_mixture'] or reference.shape[:2]!=control.shape:
            raise ValueError('One explicit original-panel state-mixture scenario required')
        if settings['strengths']!=[0,.25,.5,.75,1] or len(set(settings['noise_seeds']))!=len(settings['noise_seeds']):
            raise ValueError('Full predeclared RNA-state mixture and unique noise seed grid required')
        budget=allocate_counts(total,truth);actual_truth=budget/total
        if not np.array_equal(budget,np.asarray(original_control).sum(axis=0)):
            raise ValueError('Original actual type RNA contribution must replay exactly')
        arrays={**split_counts,'validation_control_probability':control,'validation_stimulated_probability':stimulated,
            'response_half_log2_direction':np.log2(response[1]/response[0]),
            'validation_half_log2_direction':np.log2(stimulated/control),'type_counts':budget}
        queries=[]
        for noise in settings['noise_seeds']:
            for rho in settings['strengths']:
                state_budget=np.stack([allocate_counts(int(n),np.array([1-rho,rho])) for n in budget])
                # Columns order type0-control,type0-stim,type1-control,... .
                p=np.stack([control,stimulated],axis=2).reshape(len(control),-1)
                generated=draw_counts(p,state_budget.ravel(),seed=seed_for(settings['seed'],identity,'state-RNA-counts',noise))
                generated=generated.reshape(len(control),control.shape[1],2)
                if not np.array_equal(generated.sum(axis=0),state_budget):raise AssertionError('Realized state RNA budget changed')
                if not np.array_equal(generated.sum(axis=(0,2)),budget):raise AssertionError('Realized type RNA budget changed')
                y=generated.sum(axis=(1,2));realized=np.divide(state_budget[:,1],budget,out=np.zeros(len(budget),float),where=budget>0)
                changed=control*(1-realized)[None,:]+stimulated*realized[None,:]
                queries.append({'scenario':'heldout_state_mixture','strength':rho,'noise_seed':noise,
                    'actual_type_counts':budget.tolist(),'actual_state_counts':state_budget.tolist(),
                    'actual_stimulated_RNA_share_by_type':realized.tolist(),'truth':actual_truth.tolist(),
                    'total_RNA_count':total,'generator_qualified':True,'generator_status':'independent_cell_halves_fixed_type_and_state_RNA',
                    'counts':y,'counts_sha256':hashlib.sha256(np.asarray(y,dtype='<i8').tobytes()).hexdigest(),
                    'expression_KL':weighted_kl(control,changed,actual_truth),
                    'learned_programs_used_by_generator':False,'response_half_used_for_query_generation':False})
        return queries,arrays
    return build
