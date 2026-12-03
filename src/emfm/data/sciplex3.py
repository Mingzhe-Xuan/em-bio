"""Recover source identities and the original dual-hash QC, without RNA analysis."""

import csv
import gzip
import math


def read_original_rows(path):
    """Read the GEO R table, whose implicit row names are absent from its header."""
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8', newline='') as handle:
        reader = csv.reader(handle, delimiter=' ', quotechar='"', escapechar='\\',
                            skipinitialspace=True, strict=True)
        header = next(reader)
        if 'cell' not in header or len(set(header)) != len(header):
            raise ValueError('Unique source columns including cell are required')
        mode = None
        for line, values in enumerate(reader, start=2):
            if not values:
                continue
            extra = len(values) - len(header)
            if extra not in (0, 1) or mode is not None and extra != mode:
                raise ValueError(f'Invalid R table column count at line {line}')
            mode = extra
            row = dict(zip(header, values[extra:], strict=True))
            if extra and values[0] != row['cell']:
                raise ValueError(f'R row name differs from cell at line {line}')
            if row['cell'] in ('', 'NA'):
                raise ValueError('Missing source cell ID')
            yield row


def read_hash_map(path):
    names = ('well_oligo', 'plate_oligo', 'cell_type', 'replicate', 'time_point', 'drug_dose')
    mapping = {}
    with open(path, encoding='utf-8', newline='') as handle:
        for values in csv.reader(handle, delimiter='\t'):
            if not values:
                continue
            if len(values) != 6 or any(x in ('', 'NA') for x in values):
                raise ValueError('Invalid six-column original hash map')
            row = dict(zip(names, values, strict=True))
            key = (row['well_oligo'], row['plate_oligo'])
            if key in mapping:
                raise ValueError('Original hash pairs must be unique')
            mapping[key] = row
    if not mapping:
        raise ValueError('Empty original hash map')
    return mapping


def read_drug_map(path):
    result = {}
    with open(path, encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle, delimiter='\t'):
            key = row['Catalog.Number']
            if key in result or not key:
                raise ValueError('Original drug catalog must be unique')
            result[key] = row['Product.Name']
    return result


def _number(value, *, allow_positive_infinity=False):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError('Missing or invalid number') from None
    if not math.isfinite(value) and not (allow_positive_infinity and value == math.inf):
        raise ValueError('Nonfinite number')
    return value


def recover_original_identity(row, hash_map, drug_map):
    reasons, qc_reasons = [], []
    key = (row.get('top_oligo_W'), row.get('top_oligo_P'))
    source = hash_map.get(key)
    identity = {'cell_id': row['cell'], 'identity_verified': False}
    if source is None:
        reasons.append('missing_or_unknown_hash_pair')
    else:
        catalog, pattern = source['drug_dose'].rsplit('_', 1)
        vehicle = catalog.startswith('S000')
        catalog = 'S0000' if vehicle else catalog
        levels = {'1': 10000., '2': 1000., '3': 100., '4': 10.}
        if pattern not in levels:
            raise ValueError('Unknown author dose pattern')
        dose = 0. if vehicle else levels[pattern]
        product = 'Vehicle' if vehicle else drug_map.get(catalog)
        expected = {**source, 'culture_plate': source['plate_oligo'],
                    'catalog_number': catalog, 'treatment': catalog,
                    'vehicle': 'TRUE' if vehicle else 'FALSE', 'product_name': product}
        if product is None:
            reasons.append('unknown_drug_catalog')
        for field, value in expected.items():
            if field == 'time_point':
                continue
            if row.get(field) != value:
                reasons.append('source_conflict:' + field)
        try:
            if _number(row.get('dose')) != dose:
                reasons.append('source_conflict:dose')
            if _number(row.get('time_point')) != _number(source['time_point']):
                reasons.append('source_conflict:time_point')
        except ValueError:
            reasons.append('missing_or_invalid_source_dose_time')
        identity.update(drug='control' if vehicle else product, catalog_number=catalog,
                        dose_encoded=dose, vehicle=vehicle, cell_line=source['cell_type'],
                        replicate=source['replicate'], time=_number(source['time_point']),
                        well=source['well_oligo'], plate=source['plate_oligo'],
                        culture_unit=source['plate_oligo'] + '::' + source['well_oligo'],
                        identity_verified=not reasons)
    for axis in ('W', 'P'):
        try:
            count = _number(row.get('hash_umis_' + axis))
            if count < 0 or not count.is_integer():
                raise ValueError('Hash count must be a nonnegative integer')
            if count < 5:
                qc_reasons.append('low_hash_umis_' + axis)
        except ValueError:
            qc_reasons.append('invalid_hash_umis_' + axis)
        try:
            if _number(row.get('top_to_second_best_ratio_' + axis), allow_positive_infinity=True) < 5:
                qc_reasons.append('low_hash_purity_' + axis)
        except ValueError:
            qc_reasons.append('invalid_hash_purity_' + axis)
    try:
        well = _number(row.get('rt_well'))
        if well < 1 or not well.is_integer():
            raise ValueError('Invalid RT well')
        if well == 1:
            qc_reasons.append('rt_well_1')
    except ValueError:
        qc_reasons.append('invalid_rt_well')
    identity.update(identity_reasons=reasons, hash_qc_reasons=qc_reasons,
                    hash_qc_pass=source is not None and not qc_reasons,
                    eligible_24h=bool(identity['identity_verified'] and not qc_reasons and identity['time'] == 24),
                    dose_unit='nM', physical_dose_unit_verified=True)
    return identity


def harmonized_conflicts(identity, labels):
    if not identity['identity_verified']:
        return ['unverified_original_identity']
    conflicts = []
    expected = {'perturbation': identity['drug'], 'cell_line': identity['cell_line'],
                'well': identity['well'], 'plate': identity['plate'], 'replicate': identity['replicate']}
    for field, value in expected.items():
        if labels.get(field) != value:
            conflicts.append(field)
    for field, value in [('dose_value', identity['dose_encoded']), ('time', identity['time'])]:
        try:
            if _number(labels.get(field)) != value:
                conflicts.append(field)
        except ValueError:
            conflicts.append(field)
    return conflicts
