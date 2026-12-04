#!/usr/bin/env bash
# Keep stdout exclusively for the native SFTP protocol.
set -euo pipefail
cd /home/xmz/projects/em-bio
test -d .git
curl --proxy socks5h://127.0.0.1:1080 --head --fail --silent --show-error \
  --connect-timeout 10 --max-time 25 --output /dev/null \
  --write-out 'SFTP_GATE_HTTP=%{http_code}\n' https://github.com/ >&2
ALL_PROXY=socks5h://127.0.0.1:1080 \
HTTP_PROXY=socks5h://127.0.0.1:1080 \
HTTPS_PROXY=socks5h://127.0.0.1:1080 \
  flock -w 45 cache/source-sync.lock git pull --ff-only origin main >&2
test -x /usr/lib/openssh/sftp-server
exec /usr/lib/openssh/sftp-server
