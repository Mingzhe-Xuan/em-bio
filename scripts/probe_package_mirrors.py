"""Measure bounded mirror transfers of one publisher-pinned public wheel."""

import argparse
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import unquote, urljoin, urlsplit, urldefrag

from emfm.data.download import sha256_file


class WheelLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/package-mirror-probe.json"))
    args = parser.parse_args()
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        parser.error("Package transfer probes require Slurm")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    cache = Path("cache/package-mirror-probe") / job_id
    cache.mkdir(parents=True, exist_ok=False)
    base = ["curl", "--disable", "--noproxy", "*", "--fail", "--silent", "--show-error",
            "--location", "--connect-timeout", "15"]
    results = []
    for number, index in enumerate(config["indices"]):
        started = time.perf_counter()
        record = {"index_host": urlsplit(index).hostname, "complete_publisher_hash_match": False}
        temporary = cache / f"{number}.whl.partial"
        try:
            page = cache / f"{number}.html"
            subprocess.run(base + ["--max-time", "30", "--max-filesize", str(4 * 2**20),
                                   "--output", str(page), index], check=True)
            links = WheelLinks()
            links.feed(page.read_text(encoding="utf-8"))
            matches = [urljoin(index, x) for x in links.links
                       if unquote(urlsplit(x).path.rsplit("/", 1)[-1]) == config["filename"]]
            if len(matches) != 1:
                raise ValueError("Pinned wheel is absent or ambiguous in index")
            url, fragment = urldefrag(matches[0])
            parsed = urlsplit(url)
            if parsed.scheme != "https" or parsed.username or parsed.password:
                raise ValueError("Expected a public HTTPS package URL")
            if fragment and fragment != f"sha256={config['sha256']}":
                raise ValueError("Mirror hash disagrees with publisher")
            response = subprocess.run(base + ["--max-time", "90", "--max-filesize", str(config["size"]),
                "--output", str(temporary), "--write-out", "%{url_effective}", url],
                check=True, text=True, stdout=subprocess.PIPE)
            record["final_host"] = urlsplit(response.stdout.strip()).hostname
            if temporary.stat().st_size != config["size"] or sha256_file(temporary) != config["sha256"]:
                raise ValueError("Complete wheel failed publisher validation")
            final = cache / f"{number}-{config['filename']}"
            temporary.replace(final)
            record.update(complete_publisher_hash_match=True, validated_file=str(final))
        except (subprocess.CalledProcessError, ValueError) as error:
            record["error"] = type(error).__name__
            if isinstance(error, subprocess.CalledProcessError):
                record["curl_exit"] = error.returncode
        record["partial_bytes"] = temporary.stat().st_size if temporary.exists() else 0
        record["seconds"] = time.perf_counter() - started
        results.append(record)
        print(json.dumps(record), flush=True)
    Path(f"logs/package-mirror-probe-{job_id}.json").write_text(json.dumps(
        {"job_id": job_id, "publisher_file": config, "routes": results,
         "scope": "Transfer availability/integrity only; no installation performed"}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
