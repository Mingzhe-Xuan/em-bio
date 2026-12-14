"""Replay the original Kang EPIC-variance fold with a larger native cap."""

import argparse
import os
from pathlib import Path
import random
from statistics import median
import sys

import numpy as np

from emfm.evaluation.efficiency.telemetry import measure_process
from records import check_file, original, read, seal, setup, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["source-cache", "archive-cache", "rscript", "storage-root"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--expected-source", required=True)
    args = parser.parse_args()
    code = Path(os.environ["EMFM_SOURCE_DIRECTORY"])
    config = read(code / "configs/convergence-recovery-v1.json")
    out, storage = setup(args)
    formal, formal_manifest = original(config["efficiency"])
    original_input, input_manifest = original(config["efficiency_input"])
    original_method, method_manifest = original(config["epic"]["native_parent"])
    timing_config = read(check_file(formal / "config.json", formal_manifest["artifacts"]["config.json"]))
    item, = [r for r in timing_config["workloads"] if r["dataset"] == "kang"
             and r["fold"] == config["epic"]["fold"]]
    folds = read(check_file(original_input / "folds.json", input_manifest["artifacts"]["folds.json"]))
    matches = [row for row in folds if row["directory"] == item["directory"]]
    if len(matches) != 1 or any(matches[0][k] != item[k] for k in matches[0].keys() & item.keys()):
        raise ValueError("Original efficiency fold must match the input producer")
    for name in ("input.npz", "source-counts.npz"):
        path = item["directory"] + "/" + name
        check_file(original_input / path, input_manifest["artifacts"][path])
    author_name = item["directory"] + "-author.json"
    original_author = read(check_file(original_method / author_name, method_manifest["artifacts"][author_name]))
    anchor_file = "trial-0134/worker/outputs.npz"
    with np.load(check_file(formal / anchor_file, formal_manifest["artifacts"][anchor_file]), allow_pickle=False) as data:
        anchor = data["cold_query_raw"].copy()
        sample_ids = data["sample_ids"].copy()

    item_path = out / "item.json"
    write(item_path, item)
    command = [sys.executable, str(code / "scripts/efficiency/statistical_worker.py"),
               "--input", str(original_input), "--item", str(item_path), "--source-cache", str(args.source_cache),
               "--archive-cache", str(args.archive_cache), "--rscript", str(args.rscript),
               "--expected-source", args.expected_source, "--method", "epic-variance"]

    def run(label, mode, budget):
        directory = out / label
        directory.mkdir()
        worker = directory / "worker"
        worker.mkdir()
        argv = command + ["--mode", mode, "--output", str(worker)]
        if budget is not None:
            argv += ["--epic-maxit", str(budget)]
        timing = measure_process(argv, stdout=directory / "stdout.txt", stderr=directory / "stderr.txt", timeout=300)
        if not timing["complete"]:
            raise RuntimeError(f"{label}: {(directory / 'stderr.txt').read_text()[-3500:]}")
        report = read(worker / "timings.json")
        grades = {}
        with np.load(worker / "outputs.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["sample_ids"], sample_ids)
            output = {}
            for call in report["calls"]:
                name = call["label"]
                detail = read(worker / (name + "-author.json"))
                if (detail["author"] != original_author["author"]
                        or detail["variability"] != original_author["variability"]
                        or call["qualified"] != all(value == 0 for value in detail["convergence_codes"])):
                    raise ValueError("Original author and native eligibility must match")
                grades[name] = detail["convergence_codes"]
                output[name] = data[name + "_raw"].copy()
        return {"mode": mode, "process": timing, "report": report, "convergence_codes": grades}, output

    baseline, output = run("original-budget", "cold", None)
    np.testing.assert_allclose(output["cold_query"], anchor, atol=1e-8, rtol=0)
    if baseline["convergence_codes"] != {"cold_query": [1.0]}:
        raise ValueError("Original native failure must replay")
    comparator, output = run("explicit-default-budget", "cold", 500)
    np.testing.assert_allclose(output["cold_query"], anchor, atol=1e-8, rtol=0)
    if comparator["convergence_codes"] != baseline["convergence_codes"]:
        raise ValueError("The explicit cap adapter must reproduce the original cap")
    probes = {}
    selected = None
    for budget in config["epic"]["iteration_budgets"]:
        record, output = run(f"probe-{budget}", "cold", budget)
        probes[budget] = record["convergence_codes"]
        if record["convergence_codes"] == {"cold_query": [0.0]}:
            selected = budget
            repaired = output["cold_query"]
            break

    summary = {"fold": item["fold"], "genes": item["genes"], "original": baseline["convergence_codes"],
               "explicit_default": comparator["convergence_codes"], "probes": probes, "selected_maxit": selected,
               "qualified": False}
    if selected is not None:
        schedule = [("cold", i) for i in range(5)] + [("warm", 0)]
        random.Random(20261214).shuffle(schedule)
        cold, warm, rss = [], [], []
        records = []
        for mode, repeat in schedule:
            record, output = run(f"measured-{mode}-{repeat}", mode, selected)
            for prediction in output.values():
                np.testing.assert_allclose(prediction, repaired, rtol=0, atol=1e-8)
            records.append(record)
            resources = record["process"]
            rss.append(resources["sampled_process_tree_peak_RSS_bytes"])
            if mode == "cold":
                cold.append(resources["wall_seconds_including_process_startup"])
            else:
                stages = {r["stage"]: r["wall_seconds"] for r in record["report"]["stages"]}
                warm = [stages[f"warm_query_{i}"] + stages[f"warm_query_{i}_calibration"]
                        for i in range(1, 6)]
        good = all(codes == [0.0] for r in records for codes in r["convergence_codes"].values())
        if good and len(cold) == len(warm) == 5 and all(v is not None for v in rss):
            summary.update(qualified=True, cold_seconds=cold, warm_seconds=warm, cold_median_s=median(cold),
                           warm_median_s=median(warm), peak_tree_rss_mib=max(rss) / 2**20,
                           max_abs_change_from_unqualified=float(np.max(np.abs(repaired - anchor))),
                           recovered_prediction=repaired.tolist(), node=os.environ.get("SLURMD_NODENAME"),
                           cpu_affinity=len(os.sched_getaffinity(0)))
        write(out / "measured-records.json", records)
    write(out / "summary.json", summary)
    seal(out, {"storage": storage, "original": config["efficiency"], "recovery_timing_only": True})
    print(summary)


if __name__ == "__main__":
    main()
