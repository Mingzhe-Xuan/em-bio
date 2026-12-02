"""Recover sci-Plex2 metadata without inferring controls from missing labels."""

import csv
import math
import re
from collections import Counter
from pathlib import Path

import h5py
import numpy as np


BARCODE = re.compile(r"^(Nutlin|Dex|SAHA|BMS)_([0-9]+(?:\.[0-9]+)?)_([AB])([A-H])(0[1-9]|1[0-2])$")
ALLOWED_DOSES = {0.0, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0}


def load_manifest(path: str | Path) -> set[str]:
    """Read exact hash labels; duplicate labels indicate an invalid manifest."""
    with Path(path).open(encoding="utf-8") as handle:
        labels = [row[0] for row in csv.reader(handle, delimiter="\t") if row]
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("Manifest must contain unique, nonempty sample labels")
    return set(labels)


def _decode(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _column(node):
    if isinstance(node, h5py.Dataset):
        return [_decode(value) for value in node[()]]
    if "codes" in node and "categories" in node:
        categories = [_decode(value) for value in node["categories"][()]]
        return [None if code == -1 else categories[code] for code in node["codes"][()]]
    if "values" in node and "mask" in node:
        return [None if missing else _decode(value) for value, missing in
                zip(node["values"][()], node["mask"][()], strict=True)]
    raise ValueError(f"Unsupported observation encoding: {node.name}")


def read_observations(path: str | Path) -> list[dict]:
    with h5py.File(path, "r") as handle:
        obs = handle["obs"]
        index_key = _decode(obs.attrs.get("_index", "_index"))
        identifiers = [str(value) for value in _column(obs[index_key])]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Duplicate observation identifiers; refusing ambiguous alignment")
        matrix = handle["X"]
        shape = matrix.shape if isinstance(matrix, h5py.Dataset) else matrix.attrs["shape"]
        if int(shape[0]) != len(identifiers):
            raise ValueError("Observation index and expression row count differ")
        columns = {_decode(key): _column(obs[_decode(key)])
                   for key in obs.attrs.get("column-order", [k for k in obs if k != index_key])}
        if any(len(values) != len(identifiers) for values in columns.values()):
            raise ValueError("Observation column lengths differ")
    return [{"cell_id": identifier, **{key: values[i] for key, values in columns.items()}}
            for i, identifier in enumerate(identifiers)]


def _number(value, allow_infinite: bool = False) -> float:
    try:
        result = float(value)
    except (ValueError, TypeError):
        return math.nan
    if math.isnan(result) or (not allow_infinite and not math.isfinite(result)):
        return math.nan
    return result


def annotate_record(record: dict, manifest: set[str]) -> dict:
    """Annotate one observation; invalid identities and hash QC remain explicit."""
    result = {"cell_id": str(record["cell_id"]), "accepted": False,
              "exclusion_reason": "", "source_hash_label": record.get("top_oligo")}
    label = record.get("top_oligo")
    if not isinstance(label, str) or not label:
        result["exclusion_reason"] = "missing_hash_identity"
        return result
    if label not in manifest:
        result["exclusion_reason"] = "hash_not_in_primary_manifest"
        return result
    match = BARCODE.fullmatch(label)
    if match is None:
        result["exclusion_reason"] = "malformed_primary_hash_position"
        return result
    drug, encoded, plate, row, col = match.groups()
    dose = float(encoded)
    if dose not in ALLOWED_DOSES:
        result["exclusion_reason"] = "unsupported_encoded_dose"
        return result
    expected_well = plate + row + col
    supplied_drug = record.get("perturbation")
    supplied_dose = _number(record.get("dose_value"))
    supplied_well = record.get("well")
    if supplied_drug != drug or supplied_dose != dose or supplied_well != expected_well:
        result["exclusion_reason"] = "harmonized_identity_conflicts_with_primary_hash"
        return result
    replicate = (int(col) - 1) % 3 + 1
    result.update(drug=drug, dose_encoded=dose, dose_scale="encoded_within_drug",
                  is_vehicle=(dose == 0), solvent="Ethanol" if drug == "Dex" else "DMSO",
                  culture_plate=plate, culture_well=row + col,
                  culture_unit=plate + ":" + row + col,
                  author_replicate=f"rep{replicate}",
                  experimental_stratum=f"{plate}:rep{replicate}")
    ratio = _number(record.get("top_to_second_best_ratio"), allow_infinite=True)
    qvalue = _number(record.get("qval_demultiplexing"))
    hash_umis = _number(record.get("hash_umis"))
    if not (ratio > 10 and 0 <= qvalue < 0.01 and hash_umis > 30):
        result["exclusion_reason"] = "fails_author_hash_qc"
        return result
    result["accepted"] = True
    return result


def recover_metadata(path: str | Path, manifest_path: str | Path) -> tuple[list[dict], dict]:
    manifest = load_manifest(manifest_path)
    observations = read_observations(path)
    records = [annotate_record(record, manifest) for record in observations]
    accepted = [record for record in records if record["accepted"]]
    strata = Counter((record["drug"], record["dose_encoded"], record["experimental_stratum"])
                     for record in accepted)
    summary = {
        "total_cells": len(records), "accepted_cells_hash_qc_only": len(accepted),
        "excluded_by_reason": dict(Counter(record["exclusion_reason"] for record in records if not record["accepted"])),
        "accepted_zero_dose_cells": sum(record["is_vehicle"] for record in accepted),
        "accepted_culture_units": len({record["culture_unit"] for record in accepted}),
        "manifest_labels": len(manifest),
        "malformed_manifest_labels": sorted(label for label in manifest if BARCODE.fullmatch(label) is None),
        "stratum_counts": [{"drug": drug, "dose_encoded": dose, "experimental_stratum": stratum,
                            "cells": count} for (drug, dose, stratum), count in sorted(strata.items())],
        "scope": "Primary hash identity and author hash QC only; no RNA QC, unit confirmation, expression fitting or causal validation.",
    }
    return records, summary


def write_metadata(records: list[dict], output: str | Path) -> None:
    fields = sorted({key for record in records for key in record})
    with Path(output).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
