"""Repair only the recorded failed fits on exact saved clinical geometry."""

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
from scipy import sparse

from emfm.data.download import sha256_file
from emfm.evaluation.count_supported_programs.fitting import fit_case
from emfm.models.count_mixture import _em_map, fit_count_mixture
from emfm.models.program_profile.model import ProgramProfile
from records import check_file, original, read, seal, setup, write


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def query_counts(case, fit, discovery, discovery_manifest, genes, sample_ids):
    if case == "blood":
        spec = fit["plan"]["blood"]
        root = Path(spec["input_directory"])
        parent = read(root / "completed.json")
        if not parent["complete"] or parent["config_sha256"] != spec["input_config_sha256"]:
            raise ValueError("Original blood count producer required")
        axes = arrays(check_file(root / "axes.npz", parent["artifacts"]["axes.npz"]))
        name = "rna-counts.npz"
    else:
        root, parent = discovery, discovery_manifest
        axes = arrays(check_file(root / "bulk-axes.npz", parent["artifacts"]["bulk-axes.npz"]))
        name = "bulk-counts.npz"
    np.testing.assert_array_equal(axes["sample_ids"], sample_ids)
    positions = {gene: i for i, gene in enumerate(axes["gene_ids"])}
    counts = sparse.load_npz(check_file(root / name, parent["artifacts"][name]))
    return counts[:, [positions[gene] for gene in genes]]


def raw_fit(y, reference, budget):
    return fit_count_mixture(y, reference, solver="squarem", max_iter=budget, tol=1e-10)


def fit_blood(y, reference, saved, budgets):
    profile = reference.reshape(len(y), -1)
    def compact(fit):
        fields = ("converged", "iterations", "map_budget", "em_map_evaluations", "message",
                  "frank_wolfe_gap_per_read")
        result = {k: fit[k] for k in fields}
        w = fit["weights"]
        result["next_map_residual"] = float(np.max(np.abs(_em_map(w, y/y.sum(), profile)-w)))
        return result

    baseline = raw_fit(y, profile, 10000)
    weights = baseline["weights"].reshape(reference.shape[1:]).sum(axis=1)
    np.testing.assert_allclose(weights, saved["weights"], rtol=0, atol=1e-8)
    if saved["converged"] != baseline["converged"]:
        raise ValueError("Original blood eligibility did not replay")
    attempts = [compact(baseline)]
    if baseline["converged"]:
        return baseline, weights, attempts
    for budget in budgets:
        recovered = raw_fit(y, profile, budget)
        attempts.append(compact(recovered))
        if recovered["converged"]:
            break
    return recovered, recovered["weights"].reshape(reference.shape[1:]).sum(axis=1), attempts


def fit_islet(y, reference, parts, plan, saved):
    start = raw_fit(y, reference.reshape(len(y), -1), 10000)["weights"].reshape(reference.shape[1:])
    evaluations = []
    original_evaluate = ProgramProfile.evaluate

    def inspect_trial(model, weights):
        try:
            return original_evaluate(model, weights)
        except ValueError:
            w = np.asarray(weights)
            evaluations.append({"minimum": float(w.min()), "sum": float(w.sum()),
                                "finite": bool(np.isfinite(w).all()), "shape": list(w.shape)})
            raise

    def run(repair):
        return fit_case(y, reference, "shared_count4", parts, plan, raw_joint=start,
                        allow_fractional_counts=bool(np.any(y != np.rint(y))),
                        safe_trial_evaluation=repair)

    try:
        with patch.object(ProgramProfile, "evaluate", inspect_trial):
            baseline = run(False)
    except ValueError as error:
        baseline = {"converged": False, "error": type(error).__name__ + ": " + str(error)}
    if (baseline["converged"] != saved["converged"]
            or baseline.get("error") != saved.get("error")):
        raise ValueError("Original islet outcome did not replay")
    repaired = run(True)
    fields = ("converged", "status", "stationarity_gap", "locally_type_identified",
              "post_RNA_type_nullspace_coupling_norm", "selected_start")
    if saved["converged"]:
        np.testing.assert_allclose(baseline["weights"], saved["weights"], rtol=0, atol=1e-8)
        if not repaired["converged"]:
            raise ValueError("Passing control regressed")
        np.testing.assert_allclose(repaired["weights"], baseline["weights"], rtol=0, atol=1e-5)
    diagnostics = {"original_invalid_evaluations": evaluations,
                   "repaired": {key: repaired[key] for key in fields},
                   "trials": [{key: trial[key] for key in ("feasible", "stationarity_passed",
                              "stationarity_gap", "iterations", "message")} for trial in repaired["trials"]]}
    return repaired, repaired["weights"], diagnostics


def same_endpoint_rows(before, after, target):
    def key(r):
        return r["panel"], r["n"], r["method"], r.get("endpoint")
    updated = {key(r): r for r in after}
    for row in before:
        if not row["eligible"] and (row["panel"], row["method"]) == target:
            continue
        if updated[key(row)] != row:
            raise ValueError(f"An unaffected endpoint failed to replay: {key(row)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["blood", "pancreas"], required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--expected-source", required=True)
    parser.add_argument("--storage-root", type=Path, required=True)
    args = parser.parse_args()
    code = Path(os.environ["EMFM_SOURCE_DIRECTORY"])
    config = read(code / "configs/convergence-recovery-v1.json")
    out, storage = setup(args)
    spec = config["clinical_repairs"][args.case]
    panel, method = spec["panel"], spec["method"]
    root, manifest = original(config[args.case])
    audit, audit_manifest = original(config["audit"])
    analysis_root, analysis = original(config[args.case + "_analysis"])
    if (manifest["audit_sha256"] != config["audit"]["manifest_sha256"]
            or analysis["parent_fit_sha256"] != config[args.case]["manifest_sha256"]):
        raise ValueError("Original clinical provenance does not match")
    plan_path = code / "configs/deconvolution-count-supported-programs-v1.json"
    if sha256_file(plan_path) != manifest["GPGA_original_settings_sha256"]:
        raise ValueError("Original GPGA plan does not match")
    plan = read(plan_path)
    endpoints = check_file(analysis_root / "application-results.json", analysis["artifacts"]["application-results.json"])

    derived = out / "derived-fit"
    derived.mkdir()
    for name, checksum in manifest["artifacts"].items():
        shutil.copyfile(check_file(root / name, checksum), derived / name)
    name = f"panel-{panel}"
    geometry = arrays(derived / (name + "-geometry.npz"))
    predictions = derived / (name + "-predictions.npz")
    saved = arrays(predictions)
    trace_path = derived / (name + "-traces.jsonl.gz")
    with gzip.open(trace_path, "rt", encoding="utf-8") as stream:
        traces = [json.loads(line) for line in stream]
    trace_by_id = {r["sample_id"]: r for r in traces if r["method"] == method}
    flags = saved[method + "__qualified"]
    if len(trace_by_id) != len(flags) or int((~flags).sum()) != spec["failures"]:
        raise ValueError("Unexpected original failed-fit count")
    counts = query_counts(args.case, manifest, audit, audit_manifest, geometry["gene_ids"], saved["sample_ids"])
    reference = geometry["reference"]
    parts = {key.removeprefix("partition_"): value for key, value in geometry.items() if key.startswith("partition_")}
    records = []
    for index in [int(np.flatnonzero(flags)[0]), *np.flatnonzero(~flags)]:
        originally_qualified = bool(flags[index])
        row = trace_by_id[saved["sample_ids"][index]]
        if row["fit"]["converged"] != originally_qualified:
            raise ValueError("Archive qualification flags disagree")
        y = counts[index].toarray().ravel().astype(float)
        if args.case == "blood":
            fit, weights, diagnostics = fit_blood(y, reference, row["fit"], spec["map_budgets"])
        else:
            fit, weights, diagnostics = fit_islet(y, reference, parts, plan, row["fit"])
        records.append({"role": "passing control" if originally_qualified else "failed original",
                        "row": int(index), "qualified": bool(fit["converged"]), "diagnostics": diagnostics})
        if not originally_qualified and fit["converged"]:
            if not np.isfinite(weights).all() or np.any(weights < 0) or abs(weights.sum()-1)>1e-8:
                raise ValueError("Recovered output must pass its original simplex gate")
            flags[index] = True
            saved[method][index] = weights
            row["fit"] = {key: value for key, value in fit.items()
                          if key not in ("starts", "objective_history_per_read", "probability")}
            row["fit"]["weights"] = weights
    np.savez_compressed(predictions, **saved)
    with gzip.open(trace_path, "wt", encoding="utf-8") as stream:
        for row in traces:
            stream.write(json.dumps(row, allow_nan=False, default=lambda value: value.tolist()) + "\n")
    panel_summaries = manifest["panels"]
    next(row for row in panel_summaries if row["panel"] == panel)["qualified"][method] = int(flags.sum())
    write(derived / "fit-summary.json", panel_summaries)
    seal(derived, {**manifest, "original_manifest_sha256": config[args.case]["manifest_sha256"],
                   "recovery_only": True, "phenotypes_used_for_model_fitting": False})
    write(out / "diagnostics.json", records)

    analysis_id = args.run_id + "-analysis"
    subprocess.run([sys.executable, str(code / "scripts/downstream_applications/analyze.py"),
                    "--fit-directory", str(derived), "--storage-root", str(args.storage_root),
                    "--run-id", analysis_id], check=True, stdout=subprocess.DEVNULL)
    evaluated = args.storage_root / "runs/downstream-applications" / analysis_id
    if (evaluated / "subject-subsets.json").read_bytes() != (analysis_root / "subject-subsets.json").read_bytes():
        raise ValueError("Original subject roster did not replay")
    results = read(evaluated / "application-results.json")
    same_endpoint_rows(read(endpoints), results, (panel, method))
    full = max(r["n"] for r in results)
    recovered = [r for r in results if r["panel"] == panel and r["n"] == full and r["method"] == method]
    paired = [r for r in read(evaluated / "paired-flow-errors.json")
              if r["panel"] == panel and r["n"] == full and r["control"] == method]
    summary = {"case": args.case, "panel": panel, "method": method, "diagnostics": records,
               "full_cohort": recovered, "paired_flow_errors": paired}
    write(out / "summary.json", summary)
    seal(out, {"storage": storage, "original": config[args.case], "analysis": str(evaluated),
               "analysis_manifest_sha256": sha256_file(evaluated / "completed.json")})
    print(json.dumps({"run": args.run_id, "qualified": int(flags.sum()), "cohort": full,
                      "complete_endpoint": all(r["eligible"] for r in recovered)}))


if __name__ == "__main__":
    main()
