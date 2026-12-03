"""Install pinned SE inference dependencies into the already recorded FM venv."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from functools import partial
import zipfile

from emfm.data.download import curl_chunk, download_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-record", type=Path, required=True)
    parser.add_argument("--profile", choices=("se", "st"), default="se")
    parser.add_argument("--index-url", default="https://pypi.org/simple/", choices=[
        "https://pypi.org/simple/", "https://mirrors.ustc.edu.cn/pypi/simple/",
        "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple/"])
    args = parser.parse_args()
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        parser.error("Runtime installation must run through Slurm")
    root = Path.cwd().resolve()
    venv = root / ".venv-fm"
    record = json.loads(args.bootstrap_record.read_text(encoding="utf-8"))
    if Path(record["venv"]).resolve() != venv or not (venv / "bin/python").is_file():
        raise ValueError("An existing, recorded task FM environment is required")
    python = venv / "bin/python"
    actual_version = subprocess.check_output([str(python), "--version"], text=True).strip()
    if actual_version != record["python"]:
        raise ValueError("FM interpreter differs from the recorded bootstrap")
    uv = root / "cache/fm-python-bootstrap/uv"
    env = dict(os.environ)
    env.update(UV_CACHE_DIR=str(root / "cache/uv"), UV_NO_PROGRESS="1")
    for key in ("ALL_PROXY", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "http_proxy", "https_proxy"):
        env.pop(key, None)
    started = time.perf_counter()
    torch_wheel = json.loads(Path("configs/torch-cu128-wheel.json").read_text(encoding="utf-8"))
    torch_path = root / "cache/fm-wheels" / torch_wheel["filename"]
    probe_urls = [args.index_url]
    if not torch_path.exists():
        probe_urls.append(torch_wheel["url"].split("#")[0])
    for url in probe_urls:
        subprocess.run(["curl", "--disable", "--noproxy", "*", "--head", "--fail", "--location",
                        "--silent", "--show-error", "--connect-timeout", "20", "--max-time", "45",
                        "--output", "/dev/null", url], env=env, check=True)
    base = [str(uv), "--no-config", "pip", "install", "--python", str(python)]
    download_file(torch_wheel["url"].split("#")[0], torch_path,
                  torch_wheel["size"], torch_wheel["sha256"], chunk_bytes=4 * 2**20,
                  fetch=partial(curl_chunk, direct=True),
                  progress=lambda message: print(message, flush=True))
    subprocess.run(base + [str(torch_path), "--index-url", args.index_url],
                   env=env, check=True, timeout=2400)
    requirements = ("configs/requirements-state-transition.txt" if args.profile == "st"
                    else "configs/requirements-state-embedding.txt")
    subprocess.run(base + ["--requirement", requirements, "--constraint",
                          "configs/constraints-fm.txt", "--index-url", args.index_url],
                   env=env, check=True, timeout=2400)
    source = json.loads(Path("configs/state-source.json").read_text(encoding="utf-8"))
    source_cache = root / "cache/foundation-source"
    archive = source_cache / f"state-{source['commit']}.zip"
    download_file(source["url"], archive, source["size"], source["sha256"],
                  chunk_bytes=4 * 2**20, fetch=partial(curl_chunk, direct=True))
    with zipfile.ZipFile(archive) as z:
        prefix = f"state-{source['commit']}"
        if any(Path(x.filename).is_absolute() or ".." in Path(x.filename).parts
               or Path(x.filename).parts[0] != prefix or (x.external_attr >> 16) & 0o170000 == 0o120000
               for x in z.infolist()) or sum(x.file_size for x in z.infolist()) > 100 * 2**20:
            raise ValueError("Unexpected paths or size in the pinned source archive")
        z.extractall(source_cache)
    subprocess.run([str(python), "-m", "pip", "check"], env=env, check=True)
    freeze = subprocess.check_output([str(python), "-m", "pip", "freeze"], env=env, text=True)
    Path(f"logs/fm-runtime-freeze-{job_id}.txt").write_text(freeze, encoding="utf-8")
    packages = ['torch', 'numpy', 'scipy', 'pandas', 'h5py', 'lightning', 'safetensors']
    if args.profile == "st":
        packages.append('transformers')
    versions = subprocess.check_output([str(python), "-c",
        "import json; from importlib.metadata import version; "
        f"print(json.dumps({{x:version(x) for x in {packages!r}}}))"],
        env=env, text=True)
    versions = json.loads(versions)
    if versions["torch"] != "2.7.1+cu128":
        raise ValueError("Expected pinned CUDA-enabled Torch build")
    result = {"job_id": job_id, "python": actual_version, "venv": str(venv), "packages": versions,
              "state_source": source, "source_path": str(source_cache / prefix / "src"),
              "torch_wheel": torch_wheel,
              "package_index": args.index_url,
              "profile": args.profile, "requirements": requirements,
              "seconds": time.perf_counter() - started,
              "scope": "Dependency installation only; GPU kernels and model loading not yet verified"}
    Path(f"logs/fm-runtime-{job_id}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
