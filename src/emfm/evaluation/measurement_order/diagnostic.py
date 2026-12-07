"""Summarize numerical eligibility without fitting or reading evaluation truth."""
def diagnose(records):
    methods={}
    for fold in records:
        for name,r in fold['methods'].items():
            if name=='original_count_mean_calibration':continue
            a=methods.setdefault(name,{'folds':0,'qualified_folds':0,'ineligible_calibration_folds':0,
                'query_attempts':0,'qualified_queries':0,'upstream_skipped_queries':0,'failed_queries':[]})
            a['folds']+=1;a['qualified_folds']+=int(r['qualified'])
            a['ineligible_calibration_folds']+=int(not r['calibration']['qualified'])
            for sample,q in zip(fold['evaluation_ids'],r['queries']):
                a['query_attempts']+=1;a['qualified_queries']+=int(q['qualified'])
                if q.get('reason')=='calibration_ineligible':a['upstream_skipped_queries']+=1
                if not q['qualified']:
                    values=[t['simplex_first_order_residual'] for t in q['trials']
                            if t.get('simplex_first_order_residual') is not None]
                    a['failed_queries'].append({'fold':fold['fold'],'sample_id':sample,
                        'reason':q.get('reason','no_start_passed_stationarity'),
                        'trials':len(q['trials']),'minimum_first_order_residual':min(values) if values else None,
                        'optimizer_successes':sum(t.get('optimizer_success',False) for t in q['trials'])})
    return {'methods':methods,'new_fits':0,'query_truth_used':False}
