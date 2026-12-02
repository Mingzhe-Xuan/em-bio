#!/usr/bin/env bash
# Run from the task repository on the login node, after the required git pull.
set -euo pipefail
test -f configs/requirements-cpu.txt
test -f pyproject.toml
: "${ALL_PROXY:?Explicit task proxy is required}"
mkdir -p cache/bootstrap logs
python3 -m venv --without-pip .venv
for task_package in PySocks/1.7.1 pip/25.1.1; do
  task_name=${task_package%/*}
  curl --proxy "$ALL_PROXY" --fail --silent --show-error --max-time 40 \
    "https://pypi.org/pypi/$task_package/json" -o "cache/bootstrap/$task_name-pypi.json"
  read -r task_filename task_url task_sha < <(.venv/bin/python -c \
    'import json,sys; d=json.load(open(sys.argv[1])); w=next(x for x in d["urls"] if x["packagetype"]=="bdist_wheel"); print(w["filename"],w["url"],w["digests"]["sha256"])' \
    "cache/bootstrap/$task_name-pypi.json")
  case "$task_filename" in */*|*\\*) printf 'Unsafe wheel filename\n' >&2; exit 3 ;; esac
  curl --proxy "$ALL_PROXY" --fail --silent --show-error --max-time 90 \
    "$task_url" -o "cache/bootstrap/$task_filename"
  .venv/bin/python -c \
    'import hashlib,sys; assert hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest()==sys.argv[2]' \
    "cache/bootstrap/$task_filename" "$task_sha"
  if [ "$task_name" = pip ]; then
    task_pip_wheel=$task_filename
  else
    task_socks_wheel=$task_filename
  fi
done
PYTHONPATH="$PWD/cache/bootstrap/$task_pip_wheel" .venv/bin/python -m pip install --no-index \
  "cache/bootstrap/$task_pip_wheel" "cache/bootstrap/$task_socks_wheel"
.venv/bin/python -m pip install --only-binary=:all: -r configs/requirements-cpu.txt \
  setuptools==75.8.2 wheel==0.45.1
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv/bin/python -m pip freeze > logs/environment-cpu-freeze.txt
.venv/bin/python -c \
  'import sys,numpy,scipy,h5py,sklearn; print({"python":sys.version,"numpy":numpy.__version__,"scipy":scipy.__version__,"h5py":h5py.__version__,"sklearn":sklearn.__version__})'
