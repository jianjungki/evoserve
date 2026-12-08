#!/usr/bin/env bash
# WSL only: the test Harbor lives behind the Windows host's VPN route, so a
# fresh WSL session needs the route and /etc/hosts entry restored before login.
set -euo pipefail

ENVFILE="${EVOSERVE_ENV:-$HOME/.evoserve_deploy_env}"
if [ -r "$ENVFILE" ]; then
  # shellcheck disable=SC1090
  . "$ENVFILE"
fi

echo "${SUDO_PASS:?set SUDO_PASS}" | sudo -S -v 2>/dev/null

HOSTIP=$(ip route show default | awk '{print $3}')
sudo ip route replace 192.168.71.0/24 via "$HOSTIP" dev eth0
if ! grep -q test-harbor.vzoom.com /etc/hosts; then
  echo "192.168.71.10 test-harbor.vzoom.com" | sudo tee -a /etc/hosts >/dev/null
fi
echo "${HARBOR_PASS:?set HARBOR_PASS}" | sudo docker login test-harbor.vzoom.com \
  -u "${HARBOR_USER:-admin}" --password-stdin
