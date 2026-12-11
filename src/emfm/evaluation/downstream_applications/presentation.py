"""Publication selection and verified vector assets for biological applications."""
import hashlib
import json
from pathlib import Path
import re
import shutil


def primary_gpga(rows, *, endpoint=None):
    selected = [r for r in rows if r['method'] == 'GPGA' and r['primary']
                and (endpoint is None or r.get('endpoint') == endpoint)]
    if len(selected) != 1 or not selected[0]['eligible'] or selected[0]['panel'] != 1000:
        raise ValueError('Exactly one qualified prespecified GPGA primary endpoint required')
    return selected[0]


def stage_application_assets(bundle, destination, evidence, *, style=None):
    """Verify the separate application producer before copying its vector inputs."""
    bundle, destination = Path(bundle), Path(destination)
    raw = (bundle / 'completed.json').read_bytes()
    record = json.loads(raw)
    stems = ['figure6-applications', 'application-supp-islet', 'application-supp-blood']
    vectors = {s + '/' + name + '.' + ext for s in ['nature', 'icml']
               for name in stems for ext in ['pdf', 'svg']}
    expected = vectors | {'nature-application-gallery.pdf', 'icml-application-gallery.pdf'}
    if (not record.get('complete') or record.get('presentation') != 'biological-applications'
            or record.get('scientific_models_refitted') is not False
            or record.get('styles') != ['nature', 'icml']
            or not re.fullmatch('[0-9a-f]{40}', record.get('source_commit', ''))
            or not str(record.get('job_id', '')).isdigit()
            or set(record.get('artifacts', {})) != expected
            or record.get('evidence_summary_sha256') != hashlib.sha256(evidence).hexdigest()):
        raise ValueError('Complete application producer and exact publication evidence required')
    if style not in [None, 'nature', 'icml']:
        raise ValueError('Unknown publication style')
    for name, item in record['artifacts'].items():
        data = (bundle / name).read_bytes()
        if len(data) != item['size'] or hashlib.sha256(data).hexdigest() != item['sha256']:
            raise ValueError('Application vector size/SHA mismatch: ' + name)
    for name in sorted(vectors):
        if style is not None and not name.startswith(style + '/'):
            continue
        target = destination / (Path(name).name if style else name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(bundle / name, target)
    return {'source_commit': record['source_commit'], 'job_id': record['job_id'],
            'manifest_sha256': hashlib.sha256(raw).hexdigest(),
            'evidence_summary_sha256': record['evidence_summary_sha256']}
