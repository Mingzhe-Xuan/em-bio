"""Slurm software probe for the actual State CPU tensor/DataLoader IPC path."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-source',required=True)
    p.add_argument('--storage-root',type=Path);p.add_argument('--run-id');p.add_argument('--child',action='store_true');p.add_argument('--output',type=Path)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual software IPC probe requires Slurm and exact source')
    import sys,tempfile
    if a.child:
        if a.output is None or len(os.environ.get('TMPDIR','').encode('utf-8'))>60:p.error('New child output and short IPC TMPDIR required')
        import multiprocessing,torch
        from torch.utils.data import DataLoader,TensorDataset
        values=torch.arange(32,dtype=torch.int64);loader=DataLoader(TensorDataset(values),batch_size=8,num_workers=1,timeout=15)
        got=torch.cat([batch[0] for batch in loader]);torch.testing.assert_close(got,values)
        a.output.write_text(json.dumps({'passed':True,'CPU_tensor_rows':len(got),'DataLoader_workers':1,
            'literal_executable':sys.executable,'torch_version':torch.__version__,'multiprocessing_start_method':multiprocessing.get_start_method(),
            'actual_TMPDIR':os.environ['TMPDIR'],'actual_tempfile_gettempdir':tempfile.gettempdir(),'scientific_inference_performed':False},indent=2))
        return
    if a.storage_root is None or not a.run_id:p.error('Owned persistent probe output required')
    from emfm.data.download import sha256_file
    from emfm.evaluation.efficiency.environment import worker_temp_path
    from emfm.evaluation.efficiency.telemetry import measure_process
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'efficiency-ipc-probes',a.run_id,estimated_output_bytes=2**20)
    with tempfile.TemporaryDirectory(prefix='emfm-e-'+os.environ['SLURM_JOB_ID']+'-',dir='/tmp') as root:
        temporary=Path(worker_temp_path(root,0));temporary.mkdir(mode=0o700);env={**os.environ,'TMPDIR':str(temporary)}
        result=measure_process([sys.executable,str(Path(__file__).resolve()),'--child','--expected-source',a.expected_source,'--output',str(output/'child-proof.json')],
            stdout=output/'child.stdout.txt',stderr=output/'child.stderr.txt',timeout=60,env=env)
        (output/'process.json').write_text(json.dumps(result,indent=2))
        if not result['complete']:raise RuntimeError('Actual CPU tensor IPC probe failed; do not start native profiling')
        proof=json.loads((output/'child-proof.json').read_text())
        if not proof['passed'] or proof['actual_TMPDIR']!=proof['actual_tempfile_gettempdir'] or proof['CPU_tensor_rows']!=32:
            raise ValueError('Exact chosen short TMPDIR and full CPU tensor order must pass')
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'storage':storage,'complete':True,
        'software_probe_passed':True,'scientific_inference_performed':False,'artifacts':{
            q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}}
    (output/'completed.json').write_text(json.dumps(record,indent=2));print(json.dumps({'probe_passed':True,'output':str(output)}),flush=True)


if __name__=='__main__':main()
