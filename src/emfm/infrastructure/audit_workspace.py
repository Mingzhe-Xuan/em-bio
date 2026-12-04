"""Reserve one private volatile audit output without consuming persistent scratch."""
import json
import os
from pathlib import Path
import shutil


def shared_audit_output(repository,run_id,*,shm_root=Path('/dev/shm'),owner_id=None):
    if Path(run_id).name!=run_id or run_id in ('.','..'):raise ValueError('Safe basename run ID required')
    owner_id=os.getuid() if owner_id is None else owner_id
    base=Path(shm_root)
    if not base.is_dir():raise ValueError('Shared-memory filesystem must already exist')
    if shutil.disk_usage(base).free<128*1024**2:raise ValueError('At least128MiB free audit output space required')
    parent=base/f'em-bio-{owner_id}-clinical';marker=parent/'workspace.json'
    identity={'repository':str(Path(repository).resolve()),'owner_id':owner_id,'purpose':'em-bio clinical audit volatile artifacts'}
    if parent.is_symlink():raise ValueError('Audit workspace must not be a symlink')
    if parent.exists():
        if not parent.is_dir() or parent.stat().st_uid!=owner_id or not marker.is_file() or marker.is_symlink():
            raise ValueError('Existing shared workspace lacks exact owned identity')
        if json.loads(marker.read_text())!=identity:raise ValueError('Shared workspace identity mismatch')
    else:
        parent.mkdir(mode=0o700);marker.write_text(json.dumps(identity,indent=2))
    target=parent/run_id
    if target.exists() or target.is_symlink():raise FileExistsError('Refuse to overwrite any audit output')
    return target
