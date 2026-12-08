"""Background-controlled descriptions of fixed, source-only programs."""
from collections import Counter
import numpy as np
from scipy.stats import hypergeom


def partition(labels, genes):
    z = np.asarray(labels)
    if (z.shape != (genes,) or not np.issubdtype(z.dtype, np.integer)
            or not np.array_equal(np.unique(z), np.arange(len(np.unique(z))))):
        raise ValueError('Complete contiguous hard partition required; no empty-group repair')
    return z


def source_log_response(profiles, exposures):
    p, e = np.asarray(profiles, float), np.asarray(exposures, float)
    if (p.ndim != 2 or e.ndim != 1 or p.shape[1] != len(e)
            or not np.isfinite(p).all() or not np.isfinite(e).all()
            or np.any(p <= 0) or np.any(e <= 0)
            or not np.allclose(p.sum(axis=1), 1, atol=1e-10, rtol=0)):
        raise ValueError('Positive source-allocation simplexes and actual exposure required')
    return np.log2(p / (e / e.sum())[None, :])


def heldout_response(control, stimulated, labels, *, pseudocount):
    a, b = np.asarray(control, float), np.asarray(stimulated, float)
    if (a.ndim != 2 or a.shape != b.shape or min(a.shape) < 1
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or np.any(a < 0) or np.any(b < 0)
            or np.any(a.sum(axis=0) <= 0) or np.any(b.sum(axis=0) <= 0)
            or not np.isfinite(pseudocount) or pseudocount <= 0):
        raise ValueError('Paired gene-by-type counts with observed support required')
    z = partition(labels, len(a))
    normalized = [(x + pseudocount) / (x + pseudocount).sum(axis=0) for x in (a, b)]
    mass = []
    for x in normalized:
        grouped = np.zeros((len(np.unique(z)), a.shape[1]))
        np.add.at(grouped, z, x)
        mass.append(grouped)
    return np.log2(mass[1] / mass[0])


def unique_symbol_mapping(all_symbols, positions, supported, annotated):
    symbols = [str(s).strip() if s is not None else '' for s in all_symbols]
    invalid = {'', 'nan', 'None', 'NA', '<NA>'}
    occurrences = Counter(s for s in symbols if s not in invalid)
    pos, support = np.asarray(positions), np.asarray(supported)
    if (pos.ndim != 1 or not np.issubdtype(pos.dtype, np.integer)
            or len(np.unique(pos)) != len(pos) or np.any(pos < 0) or np.any(pos >= len(symbols))
            or support.shape != pos.shape or support.dtype != np.dtype(bool)):
        raise ValueError('Exact unique original gene positions and source-support mask required')
    rows = []
    for i, p in enumerate(pos):
        s = symbols[p]
        reason = ('missing_symbol' if s in invalid else 'ambiguous_symbol' if occurrences[s] != 1
                  else 'no_observed_source_support' if not support[i]
                  else 'not_annotated' if s not in annotated else 'included')
        rows.append({'panel_position': i, 'gene_position': int(p), 'symbol': s,
                     'background_eligible': reason == 'included', 'reason': reason})
    return rows


def bh_adjust(pvalues):
    p = np.asarray(pvalues, float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
        raise ValueError('Finite p-values in [0,1] required')
    if not len(p):
        return p.copy()
    order = np.argsort(p, kind='stable')
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p)+1))[::-1])[::-1]
    result = np.empty_like(p); result[order] = np.minimum(1, adjusted)
    return result


def expression_strata(mean_expression, detection, *, bins):
    a, b = np.asarray(mean_expression, float), np.asarray(detection, float)
    if (a.ndim != 1 or a.shape != b.shape or not len(a)
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or np.any(a < 0) or np.any(b < 0) or np.any(b > 1)
            or type(bins) is not int or bins < 1):
        raise ValueError('Aligned source-only expression and detection required')
    # Quantile ties stay together; identical detection must not be split by order.
    def assign(x):
        cuts = np.unique(np.quantile(x, np.arange(1, bins) / bins))
        return np.searchsorted(cuts, x, side='right')
    return assign(np.log1p(a)) * bins + assign(b)


def permute_within_strata(labels, strata, rng):
    z, s = np.asarray(labels), np.asarray(strata)
    if z.ndim != 1 or z.shape != s.shape:
        raise ValueError('Aligned labels and fixed source-only strata required')
    result = z.copy()
    for group in np.unique(s):
        index = np.flatnonzero(s == group)
        result[index] = rng.permutation(z[index])
    return result


def enrichment(labels, mapping, gene_sets, strata, *, database, minimum, maximum, repeats, seed):
    """Keep every program/eligible term, including zero hits; adjust later jointly."""
    from scipy import sparse
    z = partition(labels, len(mapping))
    s = np.asarray(strata)
    if (s.shape != z.shape or len(mapping) != len(z)
            or [r['panel_position'] for r in mapping] != list(range(len(z)))
            or type(minimum) is not int or type(maximum) is not int or not 1 <= minimum <= maximum
            or type(repeats) is not int or repeats < 1):
        raise ValueError('Aligned mapping/strata and explicit test family required')
    allowed = np.array([r['background_eligible'] for r in mapping], bool)
    universe = [r['symbol'] for r in mapping if r['background_eligible']]
    if len(universe) != len(set(universe)):
        raise ValueError('A gene symbol can occur only once in the actual background')
    lookup = {s: i for i, s in enumerate(universe)}
    terms, sizes, ri, ci, untested = [], [], [], [], []
    for name, genes in sorted(gene_sets.items()):
        index = sorted(lookup[g] for g in set(genes) & set(lookup))
        if not minimum <= len(index) <= maximum:
            untested.append({'term': name, 'background_genes': len(index), 'reason': 'outside_size_bounds'})
            continue
        ri.extend([len(terms)] * len(index)); ci.extend(index)
        terms.append(name); sizes.append(len(index))
    groups = int(z.max()) + 1
    if not terms:
        return [], {'database': database, 'background_genes': len(universe), 'tested_terms': 0,
                    'untested_terms': untested, 'programs': groups}
    membership = sparse.csr_matrix((np.ones(len(ri), dtype=np.int32), (ri, ci)), shape=(len(terms), len(universe)))
    bg_labels, bg_strata = z[allowed], s[allowed]
    onehot = np.eye(groups, dtype=np.int32)
    observed = np.asarray(membership @ onehot[bg_labels])
    exceed = np.zeros_like(observed)
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        randomized = permute_within_strata(bg_labels, bg_strata, rng)
        exceed += np.asarray(membership @ onehot[randomized]) >= observed
    rows = []
    n = len(universe)
    for m in range(groups):
        selected = {universe[i] for i in np.flatnonzero(bg_labels == m)}
        for t, (term, k) in enumerate(zip(terms, sizes)):
            hit, count = int(observed[t, m]), len(selected)
            rows.append({'database': database, 'program': m, 'term': term,
                         'background_genes': n, 'program_genes': count, 'term_genes': k,
                         'hits': hit, 'enrichment_fold': hit*n/(count*k) if count else None,
                         'p_ORA': float(hypergeom.sf(hit-1, n, k, count)) if count else 1.,
                         'p_expression_matched': float((exceed[t, m]+1)/(repeats+1)),
                         'hit_symbols': ';'.join(sorted(selected & set(gene_sets[term])))})
    counts = Counter(bg_strata.tolist())
    movable = sum(len(np.unique(bg_labels[bg_strata == g])) > 1 for g in counts)
    return rows, {'database': database, 'background_genes': n, 'tested_terms': len(terms),
                  'untested_terms': untested, 'programs': groups, 'repeats': repeats, 'seed': seed,
                  'stratum_sizes': {str(int(k)):int(v) for k,v in counts.items()}, 'movable_strata': movable,
                  'independent_biological_replicates_created': False}


def adjust_family(rows):
    """One fold, all programs and all supplied databases; no cross-fold pooling."""
    for key, target in [('p_ORA', 'q_ORA'), ('p_expression_matched', 'q_expression_matched')]:
        for row, value in zip(rows, bh_adjust([r[key] for r in rows])):
            row[target] = float(value)
    return rows
