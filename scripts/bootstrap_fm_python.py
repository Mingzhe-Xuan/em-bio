"""Create a task-local Python 3.12 venv without installing model dependencies."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import zipfile


def extract_uv(wheel, output, expected_sha256, expected_size):
    wheel, output = Path(wheel), Path(output)
    payload = wheel.read_bytes()
    if len(payload) != expected_size or hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("uv wheel failed published size/SHA-256 validation")
    with zipfile.ZipFile(wheel) as archive:
        members = [x for x in archive.infolist() if Path(x.filename).name == "uv" and not x.is_dir()]
        if len(members) != 1:
            raise ValueError("Expected exactly one uv executable")
        binary = archive.read(members[0])
    if not binary.startswith(b"\x7fELF"):
        raise ValueError("uv wheel did not contain the expected Linux ELF")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(binary)
    output.chmod(0o755)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/uv-bootstrap.json"))
    args = parser.parse_args()
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        parser.error("Python bootstrap must run through Slurm")
    root = Path.cwd().resolve()
    venv = root / ".venv-fm"
    if venv.exists():
        raise FileExistsError("Existing .venv-fm will not be overwritten")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if Path(config["filename"]).name != config["filename"]:
        raise ValueError("uv wheel filename must stay inside the task cache")
    cache = root / "cache" / "fm-python-bootstrap"
    cache.mkdir(parents=True, exist_ok=True)
    wheel = cache / config["filename"]
    if not wheel.exists():
        subprocess.run(["curl", "--disable", "--noproxy", "*", "--head", "--fail", "--location",
                        "--silent", "--show-error", "--connect-timeout", "20", "--max-time", "45",
                        "--output", "/dev/null", config["url"]], check=True)
        temporary = wheel.with_suffix(wheel.suffix + ".partial")
        subprocess.run(["curl", "--disable", "--noproxy", "*", "--fail", "--location",
                        "--connect-timeout", "20", "--max-time", "180", "--user-agent",
                        "emfm-research/0.1", "--output", str(temporary), config["url"]], check=True)
        # A mismatching download is retained for diagnosis but never executed.
        if temporary.stat().st_size != config["size"] or hashlib.sha256(
                temporary.read_bytes()).hexdigest() != config["sha256"]:
            raise ValueError("Downloaded uv wheel failed published validation")
        temporary.replace(wheel)
    uv = cache / "uv"
    extract_uv(wheel, uv, config["sha256"], config["size"])
    subprocess.run([str(uv), "--version"], check=True)
    subprocess.run(["curl", "--disable", "--noproxy", "*", "--head", "--fail", "--location",
                    "--silent", "--show-error", "--connect-timeout", "20", "--max-time", "60",
                    "--output", "/dev/null", "https://github.com/astral-sh/python-build-standalone/releases/latest"],
                   check=True)
    env = dict(os.environ)
    python_root = root / "cache" / "python"
    env.update(UV_PYTHON_INSTALL_DIR=str(python_root), UV_PYTHON_BIN_DIR=str(root / "cache" / "python-bin"),
               UV_PYTHON_INSTALL_BIN="0", UV_NO_MODIFY_PATH="1", UV_CACHE_DIR=str(root / "cache" / "uv"),
               UV_NO_PROGRESS="1")
    subprocess.run([str(uv), "--no-config", "python", "install", "3.12"], env=env, check=True, timeout=600)
    found = subprocess.check_output([str(uv), "--no-config", "python", "find", "--managed-python", "3.12"],
                                    env=env, text=True).strip()
    interpreter = Path(found).resolve()
    if not interpreter.is_relative_to(python_root.resolve()):
        raise ValueError("Managed interpreter escaped the task directory")
    subprocess.run([str(interpreter), "-m", "venv", str(venv)], check=True)
    version = subprocess.check_output([str(venv / "bin" / "python"), "--version"], text=True).strip()
    pip_version = subprocess.check_output([str(venv / "bin" / "python"), "-m", "pip", "--version"],
                                          text=True).strip()
    record = {"job_id": job_id, "uv_version": config["version"], "uv_wheel_sha256": config["sha256"],
              "interpreter": str(interpreter), "venv": str(venv), "python": version,
              "pip": pip_version, "model_dependencies_installed": False}
    (root / "logs" / f"fm-python-bootstrap-{job_id}.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
