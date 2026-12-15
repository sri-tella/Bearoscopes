#!/usr/bin/env bash
set -euo pipefail

LOCAL_PORT="${1:-8000}"
INFO="$(ssh orojoa@kodiak.baylor.edu "cat ~/min-hack/kodiak_server.json")"
REMOTE_HOST="$(echo "${INFO}" | python3 -c "import sys, json; d=json.load(sys.stdin); print(d.get('short_host') or d['host'])")"
REMOTE_PORT="$(echo "${INFO}" | python3 -c "import sys, json; print(json.load(sys.stdin).get('port', 8000))")"

echo "Forwarding localhost:${LOCAL_PORT} -> ${REMOTE_HOST}:${REMOTE_PORT} via orojoa@kodiak.baylor.edu"
exec ssh -N -L "${LOCAL_PORT}:${REMOTE_HOST}:${REMOTE_PORT}" orojoa@kodiak.baylor.edu
