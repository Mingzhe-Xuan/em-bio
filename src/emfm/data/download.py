"""Bounded HTTP range downloads with resumable prefixes and final validation."""

import hashlib
import ipaddress
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlsplit


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def curl_chunk(url, start, end, total, limit_rate=None, direct=False, resolve_addresses=None, proxy_url=None,
               *,max_time=180,retries=2,native_proxy_chain=False,http1_only=False):
    if type(http1_only) is not bool:
        raise ValueError('Explicit boolean HTTP/1.1 transport option required')
    if type(max_time) is not int or max_time<1 or type(retries) is not int or not 0<=retries<=2:
        raise ValueError('Explicit positive range deadline and at most two retries required')
    if proxy_url is not None and (direct or resolve_addresses or proxy_url != 'socks5h://127.0.0.1:1080'):
        raise ValueError('Explicit task loopback SOCKS is incompatible with direct/DNS-cache transport')
    if type(native_proxy_chain) is not bool or (native_proxy_chain and (direct or resolve_addresses or proxy_url)):
        raise ValueError('Native task proxy chain requires a boolean and no alternate transport')
    resolve = None
    if resolve_addresses:
        parsed = urlsplit(url)
        if (not direct or parsed.scheme != "https" or not parsed.hostname
                or parsed.username or parsed.password or parsed.port not in (None, 443)):
            raise ValueError("Task DNS cache requires direct HTTPS on the original host/443")
        if isinstance(resolve_addresses, str):
            raise ValueError("Task DNS addresses must be an explicit sequence")
        addresses = [ipaddress.ip_address(x) for x in resolve_addresses]
        if any(not x.is_global for x in addresses):
            raise ValueError("Task DNS cache requires public IP addresses")
        formatted = [f"[{x.compressed}]" if x.version == 6 else x.compressed for x in addresses]
        resolve = f"{parsed.hostname}:443:{','.join(formatted)}"
    with tempfile.TemporaryDirectory(prefix="emfm-range-") as directory:
        header = Path(directory) / "headers"
        body = Path(directory) / "body"
        command = ["curl", "--disable", "--fail", "--silent", "--show-error", "--location",
                   "--connect-timeout", "20", "--max-time", str(max_time), "--user-agent", "emfm-research/0.1",
                   "--retry", str(retries), "--retry-delay", "2", "--retry-all-errors",
                   "--range", f"{start}-{end}", "--max-filesize", str(end - start + 1),
                   "--dump-header", str(header), "--output", str(body),
                   "--write-out", "%{http_code}"]
        if http1_only:
            command += ['--http1.1']
        if direct:
            command += ["--noproxy", "*"]
        if proxy_url is not None:
            command += ['--proxy',proxy_url,'--noproxy','']
        if native_proxy_chain:
            command += ['--preproxy','socks5h://127.0.0.1:1080',
                        '--proxy','http://127.0.0.1:7897','--noproxy','']
        if resolve is not None:
            command += ["--resolve", resolve]
        if limit_rate is not None:
            command += ["--limit-rate", limit_rate]
        result = subprocess.run(command + [url], check=True, stdout=subprocess.PIPE)
        text = header.read_text(encoding="latin-1")
        ranges = re.findall(r"^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$", text, re.I | re.M)
        exact_range = (result.stdout.strip() == b"206" and ranges
                       and tuple(map(int, ranges[-1])) == (start, end, total))
        complete_body = result.stdout.strip() == b"200" and start == 0 and end == total - 1
        if not (exact_range or complete_body):
            raise ValueError("Server did not return the exact requested HTTP range")
        payload = body.read_bytes()
        if len(payload) != end - start + 1:
            raise ValueError("Truncated HTTP range body")
        return payload


def download_file(url, output, expected_size, expected_sha256, chunk_bytes=4 * 2**20,
                  fetch=curl_chunk, progress=print, *, expected_md5=None):
    output = Path(output)
    if expected_size < 1 or chunk_bytes < 1:
        raise ValueError("Sizes must be positive")
    if expected_sha256 is None and expected_md5 is None:
        raise ValueError("A published or audited full-file checksum is required")
    for digest, width in ((expected_sha256, 64), (expected_md5, 32)):
        if digest is not None and not re.fullmatch(f"[0-9a-f]{{{width}}}", digest):
            raise ValueError("Invalid full-file checksum format")

    def valid(path):
        if expected_sha256 is not None and sha256_file(path) != expected_sha256:
            return False
        if expected_md5 is not None:
            digest = hashlib.md5()
            with Path(path).open("rb") as handle:
                for block in iter(lambda: handle.read(2**20), b""):
                    digest.update(block)
            if digest.hexdigest() != expected_md5:
                return False
        return True
    if output.exists():
        if output.stat().st_size == expected_size and valid(output):
            return output
        raise ValueError("Existing final file failed validation; refusing to overwrite")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > expected_size:
        raise ValueError("Existing prefix exceeds the expected file size")
    while offset < expected_size:
        end = min(offset + chunk_bytes, expected_size) - 1
        payload = fetch(url, offset, end, expected_size)
        if len(payload) != end - offset + 1:
            raise ValueError("Incorrect chunk length; prefix has not been changed")
        with partial.open("ab") as handle:
            handle.write(payload)
        offset += len(payload)
        progress(f"verified_range_bytes={offset}/{expected_size}")
    if not valid(partial):
        raise ValueError("Completed prefix failed whole-file SHA-256/MD5; final file not created")
    partial.replace(output)
    progress(f"validated_file={output}")
    return output
