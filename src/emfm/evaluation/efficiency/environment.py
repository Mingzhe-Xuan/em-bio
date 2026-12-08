"""Literal original interpreter choices and measured-process version records."""
from importlib.metadata import PackageNotFoundError,version
from pathlib import PurePosixPath
import platform,sys


def worker_environment(layout,method):
    if '|' in method:
        model=method.split('|')[0]
        executable=layout.get('native_python_by_model',{}).get(model,layout['native_python'])
    else:executable=layout.get('statistical_python_by_method',{}).get(method,layout['statistical_python'])
    if (not isinstance(executable,str) or not PurePosixPath(executable).is_absolute()
            or '..' in PurePosixPath(executable).parts or '\n' in executable or '\r' in executable):
        raise ValueError('Literal absolute original interpreter required, without path traversal')
    return executable


def method_subset(methods,requested):
    if requested is None:return list(methods)
    if not requested or len(set(requested))!=len(requested) or not set(requested)<=set(methods):
        raise ValueError('Explicit unique available original method subset required')
    return [m for m in methods if m in requested]


def worker_temp_path(root,position):
    path=PurePosixPath(root)
    if (not path.is_absolute() or PurePosixPath('/tmp') not in path.parents
            or not path.name.startswith('emfm-e-') or '..' in path.parts
            or type(position) is not int or not 0<=position<100000):
        raise ValueError('Unique owned short /tmp/emfm-e- root and literal trial index required')
    value=str(path/('t'+str(position).zfill(4)))
    # Python appends pymp/listener names before binding an AF_UNIX socket.
    if len(value.encode('utf-8'))>60:raise ValueError('Worker TMPDIR must leave room for multiprocessing socket names')
    return value


def runtime_versions():
    packages={}
    for name in ['numpy','scipy','pandas','torch','transformers','scikit-learn','joblib','cvxpy','state','geneformer']:
        try:packages[name]=version(name)
        except PackageNotFoundError:packages[name]=None
    return {'python':platform.python_version(),'literal_executable':sys.executable,'packages':packages}
