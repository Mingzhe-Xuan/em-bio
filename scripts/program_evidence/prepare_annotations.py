"""Slurm-only version-matched human GO, Reactome and KEGG annotation preparation."""
import argparse,json,os
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-manifest',type=Path,default=Path('configs/program-human-annotation-resources-v1.json'))
    for flag in ['resource-root','storage-root']:p.add_argument('--'+flag,type=Path,required=True)
    for flag in ['expected-source','run-id']:p.add_argument('--'+flag,required=True)
    p.add_argument('--acquire-missing',action='store_true')
    p.add_argument('--chunk-bytes',type=int,default=2**20)
    p.add_argument('--range-seconds',type=int,default=60)
    p.add_argument('--http1-only',action='store_true')
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual annotation graph construction requires Slurm and exact submitted source')
    if not 1<=a.chunk_bytes<=2**20 or not 1<=a.range_seconds<=120:
        p.error('Finite annotation ranges at most 1 MiB and 120 seconds required')
    from emfm.data.download import sha256_file
    from emfm.evaluation.program_evidence.go_resources import prepare_annotations
    from emfm.evaluation.program_evidence.annotations import frozen_annotations
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];plan=a.raw_manifest if a.raw_manifest.is_absolute() else code/a.raw_manifest
    root=validated_persistent_root(Path.cwd(),a.storage_root);spec=json.loads(plan.read_text())
    if spec.get('schema_version')!=1 or spec.get('species')!='Homo sapiens' or set(spec['resources'])!={'ontology','human_gaf','kegg','reactome'}:
        raise ValueError('Complete frozen human raw annotation resources required')
    resource=a.resource_root.resolve()
    if a.resource_root.is_symlink() or not resource.is_relative_to(root/'cache'):raise ValueError('Owned annotation resource cache required')
    if a.acquire_missing:
        from emfm.data.download import download_file,curl_chunk
        from emfm.infrastructure.external_baselines.resources import network_health
        reactome=resource/spec['resources']['reactome']['file']
        if not reactome.is_file():raise ValueError('Supply the original exact extracted Reactome GMT before acquisition')
    health=None
    paths={}
    for key,item in spec['resources'].items():
        q=resource/item['file']
        if Path(item['file']).name!=item['file'] or q.is_symlink() or not q.resolve().is_relative_to(resource):
            raise ValueError('Safe immutable raw resource members required')
        if not q.exists() and a.acquire_missing:
            if health is None:health=network_health(attempts=3,direct_socks=True)
            download_file(item['url'],q,item['size'],item['sha256'],chunk_bytes=a.chunk_bytes,
                fetch=lambda url,start,end,total:curl_chunk(url,start,end,total,proxy_url='socks5h://127.0.0.1:1080',
                    max_time=a.range_seconds,retries=1,**({'http1_only':True} if a.http1_only else {})))
        if q.stat().st_size!=item['size'] or sha256_file(q)!=item['sha256']:
            raise ValueError('Every exact full-size raw annotation SHA required')
        paths[key]=q
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'program-annotation-resources',a.run_id,
        estimated_output_bytes=64*2**20,scratch_bytes=512*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'raw_manifest_sha256':sha256_file(plan),'storage':storage,
            'acquire_missing':a.acquire_missing,'network_health':health,'snapshot_hashes_are_not_independently_advertised_publisher_hashes':True}
    if a.http1_only:record['http1_only']=True
    if a.acquire_missing:record.update(chunk_bytes=a.chunk_bytes,range_seconds=a.range_seconds)
    (output/'config.json').write_text(json.dumps(record,indent=2))
    prepared=output/'prepared';manifest,audit=prepare_annotations(paths,spec['resources'],prepared)
    cache=root/'cache'/'annotations'/'prepared'/a.run_id
    if cache.is_symlink() or not cache.resolve().is_relative_to(root/'cache'/'annotations'):raise ValueError('Owned new prepared annotation cache only')
    cache.mkdir(parents=True,exist_ok=False)
    files=sorted(prepared.iterdir(),key=lambda q:q.name=='annotation-manifest.json')
    for q in files:
        target=cache/q.name;shutil.copyfile(q,target)
        if sha256_file(q)!=sha256_file(target):raise ValueError('Prepared cache copy changed bytes')
        destination=output/q.name
        if destination.exists():raise ValueError('Do not overwrite an earlier output')
        q.rename(destination)
    prepared.rmdir()
    path=cache/'annotation-manifest.json';databases,verification=frozen_annotations(path,sha256_file(path),cache)
    record.update(complete=True,cache=str(cache),annotation_manifest_sha256=sha256_file(path),
                  ontology_version=audit['ontology_version'],database_terms={k:len(v) for k,v in databases.items()},
                  artifacts={q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)}
                             for q in output.iterdir() if q.is_file()})
    (output/'completed.json').write_text(json.dumps(record,indent=2))
    print(json.dumps({'complete':True,'cache':str(cache),'annotation_manifest_sha256':record['annotation_manifest_sha256'],
                      'database_terms':record['database_terms'],'ontology_version':audit['ontology_version']}),flush=True)


if __name__=='__main__':main()
