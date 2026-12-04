"""Complete-grid aggregation of scalar technical platform-stress scores only."""
from itertools import product
import math


FAMILY_MODELS={
    'classical':('raw-common-genes','count-em-raw','count-em-calibrated','count-nnls-raw','count-nnls-calibrated','uniform'),
    'state-se600m':('cell','full','dataset','native-inner-selected'),
    'state-se100m':('cell','full','dataset','native-inner-selected'),
    'geneformer-v1':('mean-last','mean-penultimate','concatenated-native-views','native-inner-selected')}
PLATFORMS=('celseq2','sortseq');AMOUNTS=(3.75,7.5,15.,30.);QUERY_WELLS=(15,41,32,36)


def summarize_platform_scores(rows):
    expected={(family,model,seed,amount,r,c,q) for family,models in FAMILY_MODELS.items()
        for model in models for seed,amount,r,c,q in product(range(5),AMOUNTS,PLATFORMS,PLATFORMS,PLATFORMS)}
    indexed={}
    for row in rows:
        key=tuple(row[k] for k in ('family','model','seed','held_amount_pg','reference_platform','calibration_platform','query_platform'))
        if key not in expected or key in indexed:raise ValueError('Unique complete predeclared scalar score grid required')
        family,model,seed,amount,r,c,q=key;mse=row['nominal_fraction_macro_mse'];rmse=row['nominal_fraction_macro_rmse']
        if (type(seed) is not int or not math.isfinite(mse) or mse<0 or not math.isfinite(rmse)
                or abs(rmse-math.sqrt(mse))>1e-12 or row['query_wells']!=QUERY_WELLS[AMOUNTS.index(amount)]
                or type(row['reference_matched']) is not bool or row['reference_matched']!=(r==q)
                or type(row['calibration_matched']) is not bool or row['calibration_matched']!=(c==q)):
            raise ValueError('Exact axes, measured query counts, match flags and finite scalar MSE/RMSE required')
        indexed[key]=mse
    if set(indexed)!=expected:raise ValueError('Missing predeclared family/model/seed/reference/calibration/query fold')
    for model,seed,amount,r,q in product(('count-em-raw','count-nnls-raw'),range(5),AMOUNTS,PLATFORMS,PLATFORMS):
        values=[indexed[('classical',model,seed,amount,r,c,q)] for c in PLATFORMS]
        if values[0]!=values[1]:raise ValueError('Uncalibrated count predictions must not depend on calibration-platform choice')
    result={'scope':'Technical RNA-mixture point estimates; allocation ranges are not biological confidence intervals',
        'scalar_rows':len(rows),'trained_cases_per_family':80,'target_folds_per_method':160,
        'aggregation':'Square root of equal-fold mean MSE; no query-well weighting or mean of fold RMSE',
        'by_condition':[],'by_direction':[],'overall':[],'paired_primary_comparisons':[]}
    methods=[(f,m) for f,models in FAMILY_MODELS.items() for m in models]
    def aggregate(keys):
        seed_mse=[sum(indexed[k] for k in keys if k[2]==seed)/sum(k[2]==seed for k in keys) for seed in range(5)]
        values=[math.sqrt(value) for value in seed_mse]
        return {'macro_rmse':math.sqrt(sum(indexed[k] for k in keys)/len(keys)),
            'folds':len(keys),'allocation_rmse':values,'allocation_range':[min(values),max(values)]}
    for family,model in methods:
        keys=[k for k in indexed if k[:2]==(family,model)]
        result['overall'].append({'family':family,'model':model,**aggregate(keys)})
        for rm,cm in product((True,False),repeat=2):
            condition=[k for k in keys if (k[4]==k[6])==rm and (k[5]==k[6])==cm]
            info={'family':family,'model':model,'reference_matched':rm,'calibration_matched':cm}
            result['by_condition'].append({**info,**aggregate(condition)})
            for query in PLATFORMS:
                result['by_direction'].append({**info,'query_platform':query,
                    **aggregate([k for k in condition if k[6]==query])})
    for family in ('state-se600m','state-se100m','geneformer-v1'):
        for rm,cm in product((True,False),repeat=2):
            keys=[k for k in indexed if k[:2]==('classical','count-em-calibrated')
                and (k[4]==k[6])==rm and (k[5]==k[6])==cm]
            gaps=[indexed[k]-indexed[(family,'native-inner-selected',*k[2:])] for k in keys]
            result['paired_primary_comparisons'].append({'foundation_family':family,'reference_matched':rm,
                'calibration_matched':cm,'em_lower_mse_folds':sum(v<0 for v in gaps),
                'em_higher_mse_folds':sum(v>0 for v in gaps),'ties':sum(v==0 for v in gaps),
                'total_technical_folds':len(gaps),'mean_em_minus_fm_mse':sum(gaps)/len(gaps)})
    return result
