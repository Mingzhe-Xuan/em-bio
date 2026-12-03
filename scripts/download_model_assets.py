"""Fetch pinned public model files, accepting only complete publisher hashes."""

import argparse
from functools import partial
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import urlsplit

from emfm.data.download import curl_chunk, download_file


def validate_manifest(manifest):
    if not manifest.get("repository") or not re.fullmatch(r"[0-9a-f]{40}", manifest.get("revision", "")):
        raise ValueError("A publisher repository and exact revision are required")
    if not manifest.get("hash_source") or not manifest.get("assets"):
        raise ValueError("Publisher hash provenance and assets are required")
    names = []
    for asset in manifest["assets"]:
        name = asset["filename"]
        if not name or name in (".", "..") or "/" in name or "\\" in name or ":" in name:
            raise ValueError("Asset filename must be a basename")
        if not isinstance(asset["size"], int) or asset["size"] <= 0:
            raise ValueError("Asset size must be positive")
        if not re.fullmatch(r"[0-9a-f]{64}", asset["sha256"]):
            raise ValueError("A complete SHA-256 is required")
        for field in ("url", "publisher_url"):
            parsed = urlsplit(asset[field])
            if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
                raise ValueError("Only public credential-free HTTPS URLs are supported")
        if manifest["revision"] not in asset["publisher_url"]:
            raise ValueError("Publisher URL must name the pinned revision")
        names.append(name)
    if len(names) != len(set(names)):
        raise ValueError("Asset names must be unique")
    return manifest


def validate_dns_cache(host, addresses, source, manifest):
    if not any((host, addresses, source)):
        return None
    if not all((host, addresses, source)) or isinstance(addresses, str):
        raise ValueError('Task DNS cache requires a host, explicit address list and lookup source')
    if {urlsplit(a['url']).hostname for a in manifest['assets']} != {host}:
        raise ValueError('Task DNS host must match every original asset URL')
    if any(not ipaddress.ip_address(address).is_global for address in addresses):
        raise ValueError('Only public DNS cache addresses are accepted')
    return {'host':host, 'addresses':list(addresses), 'lookup_source':source,
            'scope':'Process-local curl resolution only; original HTTPS hostname/TLS remain enforced'}


def validate_transport(transport, dns_cache):
    if transport == 'direct':
        return None
    if transport != 'loopback-socks' or dns_cache is not None:
        raise ValueError('Loopback SOCKS and direct DNS-cache transport must remain separate')
    return 'socks5h://127.0.0.1:1080'


def probe_loopback_proxy(proxy_url):
    started=time.perf_counter()
    result=subprocess.run(['curl','--disable','--proxy',proxy_url,'--noproxy','',
        '--head','--fail','--silent','--show-error','--connect-timeout','10','--max-time','25',
        '--output',os.devnull,'--write-out','%{http_code}','https://github.com/'],
        capture_output=True,text=True,check=True,timeout=30)
    if result.stdout.strip() != '200':
        raise RuntimeError('Compute-job end-to-end proxy health did not return HTTP 200')
    return {'url':'https://github.com/','http_status':'200','seconds':time.perf_counter()-started,
            'scope':'Checked inside this job before any asset download; actual assets retain exact range/full SHA gates'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/state-se100m-assets.json"))
    parser.add_argument("--output", type=Path, default=Path("models/state-se100m"))
    parser.add_argument("--chunk-mib", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument('--resolve-host')
    parser.add_argument('--resolve-address', action='append', default=[])
    parser.add_argument('--resolve-source')
    parser.add_argument('--transport',choices=('direct','loopback-socks'),default='direct')
    args = parser.parse_args()
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        parser.error("Model asset downloads must run through Slurm")
    manifest = validate_manifest(json.loads(args.manifest.read_text(encoding="utf-8")))
    dns_cache = validate_dns_cache(args.resolve_host, args.resolve_address, args.resolve_source, manifest)
    proxy_url = validate_transport(args.transport,dns_cache)
    root = (Path.cwd() / "models").resolve()
    output = args.output.resolve()
    if not output.is_relative_to(root):
        raise ValueError("Model outputs must remain inside this task's models directory")
    started = time.perf_counter()
    proxy_health = probe_loopback_proxy(proxy_url) if proxy_url is not None else None
    for asset in manifest["assets"]:
        print(json.dumps({"asset": asset["filename"], "expected_bytes": asset["size"]}), flush=True)
        download_file(asset["url"], output / asset["filename"], asset["size"], asset["sha256"],
                      chunk_bytes=args.chunk_mib * 2**20,
                      fetch=partial(curl_chunk, direct=proxy_url is None,
                                    resolve_addresses=args.resolve_address,proxy_url=proxy_url),
                      progress=lambda message: print(message, flush=True))
    record = {"job_id": job_id, "manifest": manifest, "output": str(output), 'task_dns_cache':dns_cache,
              'transport':args.transport,'proxy_health':proxy_health,
              "seconds": time.perf_counter() - started, "all_full_hashes_validated": True,
              "scope": "Asset integrity only; model loading/inference not yet verified"}
    Path(f"logs/model-assets-{job_id}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
