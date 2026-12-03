"""Training-only response-prediction payloads, excluding query cell embeddings."""

import numpy as np


def validate_task_ids(tasks):
    import re

    if (not tasks or len(set(tasks)) != len(tasks)
            or any(not isinstance(x, str) or not re.fullmatch(r'[A-Za-z0-9_]{1,80}', x) for x in tasks)):
        raise ValueError('Unique safe task IDs required')


def validate_task_requests(preparation, completed, tasks, doses, selection_metric=None):
    """Accept only safe, explicit task/dose pairs in the completed preparation."""
    validate_task_ids(tasks)
    if (preparation['commit'] != completed['commit'] or not tasks or not doses
            or len(set(doses)) != len(doses)
            or not np.isfinite(doses).all() or any(d <= 0 for d in doses)):
        raise ValueError('Unique safe task IDs and finite positive doses from the completed preparation required')
    allowed = {(r['drug'], r['outer_dose']) for r in completed['splits'] if r['stage'] == 'outer'}
    if any((task, dose) not in allowed for task in tasks for dose in doses):
        raise ValueError('Requested task/dose absent from completed preparation')
    if selection_metric is not None and preparation.get('selection_metric', selection_metric) != selection_metric:
        raise ValueError('Selection metric differs from the frozen preparation')

from emfm.data.preprocessing import TrainingRepresentation


def validate_embedding_alignment(embeddings, rows, cell_ids, accepted, records, width):
    embeddings, rows, cell_ids = np.asarray(embeddings), np.asarray(rows), np.asarray(cell_ids)
    expected = np.asarray(accepted, dtype=np.int64)
    ids = np.asarray([records[i]["cell_id"] for i in accepted], dtype=str)
    if embeddings.shape != (len(expected), width) or not np.isfinite(embeddings).all():
        raise ValueError("Embedding shape or finite-value contract failed")
    if not np.array_equal(rows, expected) or not np.array_equal(cell_ids, ids):
        raise ValueError("Embedding row/cell identity differs from the audited QC cohort")
    return {int(row): index for index, row in enumerate(rows)}


def make_prediction_payload(counts, embeddings, row_lookup, records, train, evaluation,
                            *, genes=1000, dimensions=10, seed=0):
    train, evaluation = np.asarray(train, dtype=int), np.asarray(evaluation, dtype=int)
    if not len(train) or not len(evaluation) or set(train) & set(evaluation):
        raise ValueError("Training/evaluation rows must be nonempty and disjoint")
    if len({records[i]["drug"] for i in np.concatenate([train, evaluation])}) != 1:
        raise ValueError("A prediction payload must contain exactly one drug")
    if {records[i]["culture_unit"] for i in train} & {records[i]["culture_unit"] for i in evaluation}:
        raise ValueError("Culture units cross the prediction split")
    if {records[i]["dose_encoded"] for i in train} & {records[i]["dose_encoded"] for i in evaluation}:
        raise ValueError("Whole doses must be withheld")
    representation = TrainingRepresentation(genes, dimensions, seed).fit(counts[train])
    training = {"embeddings": np.asarray(embeddings[[row_lookup[int(i)] for i in train]], dtype=np.float32),
                "genes": representation.features(counts[train]),
                "doses": np.asarray([records[i]["dose_encoded"] for i in train]),
                "original_rows": train,
                "cell_ids": np.asarray([records[i]["cell_id"] for i in train], dtype=str),
                "feature_indices": representation.feature_indices_,
                "pca_components": representation.pca_.components_,
                "pca_mean": representation.pca_.mean_,
                "pca_variance": representation.pca_.explained_variance_}
    evaluation_data = {"genes": representation.features(counts[evaluation]),
                       "pca_targets": representation.transform(counts[evaluation]),
                       "original_rows": evaluation,
                       "cell_ids": np.asarray([records[i]["cell_id"] for i in evaluation], dtype=str),
                       "doses": np.asarray([records[i]["dose_encoded"] for i in evaluation])}
    if not np.any(training["doses"] == 0):
        raise ValueError("Training controls are required for a perturbation predictor")
    return training, evaluation_data


def project_gene_samples(genes, training):
    genes = np.asarray(genes)
    mean, components, variance = (training[k] for k in ("pca_mean", "pca_components", "pca_variance"))
    if genes.ndim != 2 or genes.shape[1] != len(mean) or not np.isfinite(genes).all():
        raise ValueError("Predicted genes must be finite and match the training feature order")
    scale = np.sqrt(variance)
    scale = np.maximum(scale, np.finfo(scale.dtype).eps)
    return (genes @ components.T - mean @ components.T) / scale
