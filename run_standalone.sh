#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8090}"
PYTHON="${HOME}/.venvs/mujoco-studio/bin/python"

if [[ ! -x "${PYTHON}" ]]; then
  echo "Error: ${PYTHON} not found."
  exit 1
fi

echo "Starting CMPE-295A Cluttered Kitchen Robot (standalone WebViewer)..."
echo "Opening http://localhost:${PORT}/ in your browser (Ctrl+C to stop)."

# Wait until the HTTP server responds, then open Google Chrome (Safari has
# issues with WebGL2/SharedArrayBuffer + duplicate COOP/COEP headers).
(
  for _ in $(seq 1 40); do
    if curl -sf "http://localhost:${PORT}/" >/dev/null 2>&1; then
      break
    fi
    sleep 0.25
  done
  if [[ -d "/Applications/Google Chrome.app" ]]; then
    open -a "Google Chrome" "http://localhost:${PORT}/" >/dev/null 2>&1 || true
  else
    open "http://localhost:${PORT}/" >/dev/null 2>&1 || true
  fi
) &

cd "${DIR}"
exec "${PYTHON}" -m mujoco.studio.viewer \
  --gfx=web \
  --port="${PORT}" \
  --model=scene.xml \
  --plugins=sim_plugin.py,viewer_plugin.py \
  --hot_reload=all
