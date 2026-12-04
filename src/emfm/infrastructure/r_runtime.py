"""Relocate pinned Debian R files inside a new task-private Python venv."""
import os
from pathlib import Path
import shlex


def runtime_target(root):
    root = Path(root).resolve()
    target = root / '.venv-emixed-r'
    if target.is_symlink() or target.resolve() != target:
        raise ValueError('Dedicated nonsymlink task R venv required')
    if target.exists():
        raise FileExistsError('Refuse to overwrite existing R venv')
    return target


def relocate_r(venv):
    venv = Path(venv).absolute()
    prefix = venv / 'runtime'
    if venv.is_symlink() or prefix.is_symlink():
        raise ValueError('Nonsymlink private R prefix required')
    wrapper = venv / 'bin/Rscript'
    if wrapper.exists() or wrapper.is_symlink():
        raise FileExistsError('Refuse to overwrite Rscript wrapper')
    rhome = prefix / 'usr/lib/R'
    etc = prefix / 'etc/R'
    # Debian's post-install ucf step normally creates this outside the archive.
    if not (etc / 'Renviron').exists():
        (etc / 'Renviron').write_bytes((rhome / 'etc/Renviron.ucf').read_bytes())
    repaired = []
    for parent, dirs, files in os.walk(prefix, followlinks=False):
        for name in dirs + files:
            path = Path(parent) / name
            if path.is_symlink() and os.path.isabs(os.readlink(path)):
                old = os.readlink(path)
                if not old.startswith(('/etc/R/', '/usr/share/R/', '/usr/lib/R/')):
                    continue
                destination = prefix / old.lstrip('/')
                if not destination.is_file() and not destination.is_dir():
                    raise ValueError('Missing private R symlink destination: ' + old)
                path.unlink()
                path.symlink_to(os.path.relpath(destination, path.parent))
                repaired.append({'path': str(path.relative_to(prefix)), 'original': old})
    for relative in ('usr/bin/R', 'usr/lib/R/bin/R'):
        path = prefix / relative
        text = path.read_text()
        for original, replacement in (
            ('R_HOME_DIR=/usr/lib/R', 'R_HOME_DIR=' + shlex.quote(str(rhome))),
            ('R_SHARE_DIR=/usr/share/R/share', 'R_SHARE_DIR=' + shlex.quote(str(prefix / 'usr/share/R/share'))),
            ('R_INCLUDE_DIR=/usr/share/R/include', 'R_INCLUDE_DIR=' + shlex.quote(str(prefix / 'usr/share/R/include'))),
            ('R_DOC_DIR=/usr/share/R/doc', 'R_DOC_DIR=' + shlex.quote(str(prefix / 'usr/share/R/doc'))),
        ):
            if text.count(original) != 1:
                raise ValueError('Unexpected Debian R launcher layout: ' + relative)
            text = text.replace(original, replacement)
        path.write_text(text)
    lib = prefix / 'usr/lib/x86_64-linux-gnu'
    search = ':'.join(map(str, (rhome / 'lib', lib / 'blas', lib / 'lapack', lib)))
    script = ('#!/bin/sh\nset -eu\n'
              'export RHOME=' + shlex.quote(str(rhome)) + '\n'
              'export R_HOME="$RHOME"\n'
              'export LD_LIBRARY_PATH=' + shlex.quote(search) + '${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\n'
              'export R_LIBS_USER=NULL R_LIBS_SITE=NULL\n'
              'exec ' + shlex.quote(str(prefix / 'usr/bin/Rscript')) + ' "$@"\n')
    wrapper.write_text(script)
    wrapper.chmod(0o755)
    return {'rscript': str(wrapper), 'rhome': str(rhome), 'library_path': search,
            'repaired_symlinks': repaired, 'launcher_relocation_only': True}
