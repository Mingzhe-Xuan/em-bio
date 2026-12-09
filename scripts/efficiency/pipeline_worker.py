"""Slurm-only full original primary/native biological timing workload."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','item','output']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['method','expected-source']:p.add_argument('--'+name,required=True)
    p.add_argument('--mode',choices=['cold','warm'],required=True);p.add_argument('--case-index',type=int)
    p.add_argument('--state-query-mode',choices=['independent-query','original-tokenizer-context'],default='independent-query')
    p.add_argument('--state-lora-budget-audit',action='store_true')
    p.add_argument('--native-extension-profile',choices=['original316-v1']);p.add_argument('--native-extension-model-directory',type=Path)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual original-pipeline timing requires Slurm and exact submitted source')
    if not a.output.is_dir() or a.output.is_symlink():raise ValueError('New regular controller-created output directory required')
    item=json.loads(a.item.read_text());code=Path(__file__).resolve().parents[2]
    if Path(item['directory']).name!=item['directory'] or item['directory'] in ['.','..']:raise ValueError('Literal complete original fold required')
    if a.method=='shared_count4':
        if a.native_extension_profile or a.native_extension_model_directory:raise ValueError('Native extension cannot alter the primary pipeline')
        from emfm.evaluation.efficiency.primary import run_primary
        plan=json.loads((code/'configs/deconvolution-count-supported-programs-v1.json').read_text())
        run_primary(a.input,item,plan,mode=a.mode,output=a.output)
    else:
        from emfm.evaluation.efficiency.native import run_native
        model,adaptation=a.method.split('|')
        run_native(a.input,item,model,adaptation,a.case_index,code,mode=a.mode,output=a.output,state_query_mode=a.state_query_mode,
            state_lora_budget_audit=a.state_lora_budget_audit,native_extension_profile=a.native_extension_profile,
            native_extension_model_directory=a.native_extension_model_directory)


if __name__=='__main__':main()
