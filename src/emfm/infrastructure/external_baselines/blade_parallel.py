"""Synthetic native-call diagnostics; no deconvolution fitting or biological data."""
from pathlib import Path
import os,sys,tempfile,traceback
import numpy as np


def worker_environment():
    from importlib.metadata import PackageNotFoundError,version
    packages={}
    for name in ['numpy','scipy','joblib','scikit-learn','numba']:
        try:packages[name]=version(name)
        except PackageNotFoundError:packages[name]=None
    return dict(pid=os.getpid(),literal_python=sys.executable,packages=packages,
                import_paths=list(sys.path),TMPDIR=os.environ.get('TMPDIR'))


def execute(calls,*,workers,max_nbytes,temp_folder):
    from joblib import Parallel,delayed
    return Parallel(n_jobs=workers,backend='loky',max_nbytes=max_nbytes,
                    temp_folder=str(temp_folder),timeout=90)(delayed(function)(*args) for function,args in calls)


def probe(native,*,workers=2,large_rows=200000,executor=None):
    if type(workers) is not int or not 2<=workers<=4:
        raise ValueError('Two to four allocated software-probe workers required')
    if type(large_rows) is not int or large_rows<65538 or large_rows%2:
        raise ValueError('Even synthetic array size exceeding the explicit1MiB boundary required')
    if large_rows>250000:raise ValueError('The software probe must remain bounded')
    executor=execute if executor is None else executor
    phases=[]
    with tempfile.TemporaryDirectory(prefix='emfm-blade-probe-') as temporary:
        folder=Path(temporary)
        try:
            environments=executor([(worker_environment,()) for _ in range(workers)],workers=workers,
                                  max_nbytes='1M',temp_folder=folder/'environment')
            if (len(environments)!=workers or any(type(r.get('pid')) is not int or r['pid']<=0
                    or r['pid']==os.getpid() or r.get('literal_python')!=sys.executable for r in environments)):
                raise ValueError('Actual child workers using the same literal interpreter required')
            environment_error=None
        except Exception:
            environments=[];environment_error=traceback.format_exc()
        for name,rows,cap in [('small',16,'1M'),('large-memory-map',large_rows,'1M'),
                              ('large-without-memory-map',large_rows,None)]:
            values=np.tile(np.array([[1.,3.],[2.,2.]]),(rows//2,1))
            expected=values/values.sum(axis=1,keepdims=True)
            record=dict(phase=name,input_shape=list(values.shape),input_bytes=values.nbytes,
                        joblib_max_nbytes=cap,requested_workers=workers,requested_calls=2,software_check_passed=False)
            try:
                results=executor([(native,(values,2)),(native,(values,2))],workers=workers,
                                 max_nbytes=cap,temp_folder=folder/name)
                if len(results)!=2:raise ValueError('Both actual native-call results required')
                for result in results:np.testing.assert_allclose(np.asarray(result),expected,atol=1e-12,rtol=1e-12)
                record.update(software_check_passed=True,full_native_outputs_checked=True)
            except Exception:record['traceback']=traceback.format_exc()
            phases.append(record)
    return dict(parent_pid=os.getpid(),parent_literal_python=sys.executable,worker_environments=environments,
                environment_traceback=environment_error,phases=phases,
                all_software_probes_passed=environment_error is None and all(r['software_check_passed'] for r in phases),
                no_biological_data_loaded=True,no_deconvolution_fits=True,no_baseline_accuracy_or_efficiency_claim=True,
                scope='Native ExpF serialization and array transport only; not Framework/HPO or a recovered benchmark')
