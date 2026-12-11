"""Outcome-independent application identities and complete-case accounting."""
import hashlib
import math


def literal_join(sample_ids, metadata, *, sample_key, subject_key):
    ids = list(map(str, sample_ids))
    rows = list(metadata)
    names = [r[sample_key] for r in rows]
    if (not ids or len(set(ids)) != len(ids) or len(set(names)) != len(names)
            or not set(ids) <= set(names)):
        raise ValueError('Unique literal sample IDs and complete metadata required')
    lookup = dict(zip(names, rows))
    selected = [lookup[s] for s in ids]
    subjects = [r[subject_key] for r in selected]
    if any(not s for s in subjects) or len(set(subjects)) != len(subjects):
        raise ValueError('One independent subject per application sample required')
    return selected


def numeric_audit(rows, fields):
    out = {}
    for name in fields:
        values = []
        missing = 0
        for row in rows:
            value = row.get(name, '')
            if value is None or str(value).strip().lower() in ('', 'na', 'nan', 'null'):
                missing += 1
                continue
            x = float(value)
            if not math.isfinite(x):
                raise ValueError('Nonfinite phenotype is not a measured value')
            values.append(x)
        out[name] = {'observed': len(values), 'missing': missing,
                     'minimum': min(values) if values else None,
                     'maximum': max(values) if values else None}
    return out


def nested_subject_subsets(subjects, sizes, *, seed):
    ids = list(map(str, subjects))
    if not ids or len(set(ids)) != len(ids) or any(not s for s in ids):
        raise ValueError('Unique independent subject identities required')
    if not sizes or any(type(n) is not int or not 2 <= n <= len(ids) for n in sizes):
        raise ValueError('Explicit feasible subject counts required')
    ordered = sorted(ids, key=lambda s: hashlib.sha256((str(seed)+'|'+s).encode()).hexdigest())
    return {str(n): ordered[:n] for n in sizes}
