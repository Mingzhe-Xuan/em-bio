"""Descriptive summaries of already-computed fold-wise biological evidence."""
from collections import Counter
import csv
import json
from pathlib import Path
from emfm.evaluation.paired_analysis.study import write_json,write_rows


def summarize(parent,output):
    parent,output=Path(parent),Path(output)
    def read(name):
        with (parent/(name+'.tsv')).open(encoding='utf-8',newline='') as f:
            return list(csv.DictReader(f,delimiter='\t'))
    cases=json.loads((parent/'case_evidence.json').read_text())
    rows=read('enrichment_all');coverage=read('program_gene_mapping');response=read('heldout_response')
    summaries=[];programs=[];coverage_counts=Counter();recurrence={}
    for r in coverage:
        coverage_counts[r['dataset'],r['case_id'],r['database'],r['reason']]+=1
    for case in cases:
        identity={k:case[k] for k in ['dataset','case_id','donor','condition']}
        selected=[r for r in rows if all(r[k]==identity[k] for k in ['dataset','case_id'])]
        ora=[r for r in selected if float(r['q_ORA'])<=.05]
        both=[r for r in ora if float(r['q_expression_matched'])<=.05]
        summaries.append({**identity,'tested_program_term_pairs':len(selected),
                          'ORA_q_le_005':len(ora),'both_q_le_005':len(both),
                          'programs_with_ORA':len({r['program'] for r in ora}),
                          'programs_with_both':len({r['program'] for r in both})})
        for m,size in enumerate(case['program_sizes']):
            for db in sorted({r['database'] for r in selected}):
                chosen=[r for r in selected if r['program']==str(m) and r['database']==db]
                programs.append({**identity,'program':m,'database':db,'program_panel_genes':size,
                    'annotated_supported_genes':int(chosen[0]['program_genes']) if chosen else None,
                    'tested_terms':len(chosen),'ORA_q_le_005':sum(float(r['q_ORA'])<=.05 for r in chosen),
                    'both_q_le_005':sum(float(r['q_ORA'])<=.05 and float(r['q_expression_matched'])<=.05 for r in chosen)})
        for r in both:
            key=(r['dataset'],r['condition'],r['database'],r['term'])
            recurrence.setdefault(key,set()).add(r['donor'])
    write_rows(output/'functional_programs.tsv',programs)
    write_rows(output/'annotation_coverage.tsv',[dict(zip(['dataset','case_id','database','reason'],key),genes=n)
                                               for key,n in sorted(coverage_counts.items())])
    write_rows(output/'term_recurrence.tsv',[dict(zip(['dataset','condition','database','term'],key),
                                              distinct_heldout_donors=len(donors),donors=';'.join(sorted(donors)))
                                             for key,donors in sorted(recurrence.items())])
    overview={'qualified_cases':len(cases),'case_summaries':summaries,
              'total_program_term_tests':len(rows),
              'cases_with_any_ORA':sum(r['ORA_q_le_005']>0 for r in summaries),
              'cases_with_any_both':sum(r['both_q_le_005']>0 for r in summaries),
              'heldout_response_rows':len(response),
              'heldout_paired_donors':len({r['donor'] for r in response}),
              'foldwise_BH_threshold':.05,'across_fold_FDR_control_claim':False,
              'recurrence_is_descriptive_shared_training_references':True,
              'numeric_program_labels_aligned_across_folds':False,
              'new_pvalues_or_model_refits':False,'pathway_activation_claim':False}
    write_json(output/'biological_summary.json',overview)
    return overview
