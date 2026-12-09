"""Resolve all queued original-donor producers before a mechanism summary."""
from pathlib import Path
from emfm.data.download import sha256_file
from emfm.evaluation.external_baselines.io import validated_method_run


def completed_donor_layout(roster, donors, *, storage_root, repository, protocol):
    """Audit the whole declared cohort; never return a successful subset."""
    if len(donors) != len(set(donors)) or set(roster) != set(donors):
        raise ValueError('Every original donor must be declared exactly once')
    root = Path(storage_root).resolve() / 'runs/deconvolution-state-mixture'
    logs = Path(repository).resolve() / 'logs'
    result = {}
    jobs, folders, statuses, sources = set(), set(), set(), set()
    for donor in donors:
        spec = roster[donor]
        folder, status = Path(spec['directory']), Path(spec['status'])
        job = spec['job_id']
        if (not isinstance(job, str) or not job.isdecimal()
                or folder.is_symlink() or status.is_symlink()
                or not folder.resolve().is_relative_to(root)
                or not status.resolve().is_relative_to(logs)
                or folder.resolve() == root
                or status.resolve() != logs / ('job-' + job + '-status.json')
                or job in jobs or folder.resolve() in folders or status.resolve() in statuses):
            raise ValueError('Distinct exact owned producer directories, jobs and statuses required')
        manifest = folder / 'completed.json'
        if manifest.is_symlink():
            raise ValueError('An immutable ordinary producer manifest is required')
        manifest_sha = sha256_file(manifest)
        status_sha = sha256_file(status)
        done = validated_method_run(folder, status, spec['source'], manifest_sha)
        if (done.get('donor') != donor or done.get('job_id') != job
                or done.get('protocol_sha256') != protocol):
            raise ValueError('Exact original donor, submitted job and protocol required')
        result[donor] = dict(directory=str(folder.resolve()), status=str(status.resolve()),
                            source=spec['source'], manifest_sha256=manifest_sha,
                            status_sha256=status_sha)
        jobs.add(job)
        folders.add(folder.resolve())
        statuses.add(status.resolve())
        sources.add(spec['source'])
    if len(sources) != 1:
        raise ValueError('No source-version splicing within the complete mechanism experiment')
    return result
