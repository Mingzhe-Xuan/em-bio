"""Explicit dose/plate holdouts; no random cell split substitutes for a condition."""

import numpy as np


def dose_holdout(records, drug, dose, training_plate=None):
    train, test = [], []
    for i, record in enumerate(records):
        if not record.get("accepted") or record.get("drug") != drug:
            continue
        if record["dose_encoded"] == dose:
            if training_plate is None or record["culture_plate"] != training_plate:
                test.append(i)
        elif training_plate is None or record["culture_plate"] == training_plate:
            train.append(i)
    if not train or not test:
        raise ValueError("Requested experimental split has an empty side")
    train_ids = {records[i]["cell_id"] for i in train}
    test_ids = {records[i]["cell_id"] for i in test}
    train_units = {records[i]["culture_unit"] for i in train}
    test_units = {records[i]["culture_unit"] for i in test}
    if train_ids & test_ids or train_units & test_units:
        raise ValueError("Experimental units cross the train-test boundary")
    return np.asarray(train, dtype=int), np.asarray(test, dtype=int)
