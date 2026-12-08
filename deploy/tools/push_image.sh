#!/usr/bin/env bash
set -eu
VERSION="${VERSION:-0.1.11}"
ENVFILE="${EVOSERVE_ENV:-$HOME/.evoserve_deploy_env}"
[ -r "$ENVFILE" ] && . "$ENVFILE"
echo "${SUDO_PASS:?set SUDO_PASS}" | sudo -S docker push "test-harbor.vzoom.com/library/evoserve:$VERSION"
