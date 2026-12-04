"""Bounded public-resource probes; execute network access only inside Slurm."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request


def probe_resource(resource, timeout=15, opener=None):
    url = resource["url"]
    if urllib.parse.urlsplit(url).scheme != "https":
        raise ValueError("Only public HTTPS resource probes are supported")
    opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}))
    started = time.perf_counter()
    result = {"resource": resource["name"], "route": "compute-node-direct"}
    try:
        request = urllib.request.Request(url, headers={"Range": "bytes=0-1023",
                                          "Accept-Encoding": "identity",
                                          "User-Agent": "emfm-research/0.1"})
        try:
            response = opener.open(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            body = response.read(1024)
            status = int(response.status)
            result.update(status=status, sample_bytes=len(body),
                          accessible=status in (200, 206),
                          final_host=urllib.parse.urlsplit(response.geturl()).hostname,
                          content_range=response.headers.get("Content-Range"),
                          content_type=response.headers.get("Content-Type"))
    except Exception as error:
        result.update(accessible=False, error=type(error).__name__, error_message=str(getattr(error,'reason',error))[:500])
    result["seconds"] = time.perf_counter() - started
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/fm-resource-probe.json"))
    args = parser.parse_args()
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        parser.error("Resource network probes must run through Slurm")
    resources = json.loads(args.config.read_text(encoding="utf-8"))["requests"]
    results = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        pending = [executor.submit(probe_resource, resource) for resource in resources]
        for future in as_completed(pending):
            result = future.result()
            results.append(result)
            print(json.dumps(result, allow_nan=False), flush=True)
    path = Path("logs") / f"fm-resource-probe-{job_id}.json"
    path.write_text(json.dumps({"job_id": job_id, "resources": results,
                               "scope": "Availability only; no complete artifact or model validated"},
                              indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
