#!/usr/bin/env bash
set -eu
VERSION="${VERSION:-0.1.15}"
ENVFILE="${EVOSERVE_ENV:-$HOME/.evoserve_deploy_env}"
[ -r "$ENVFILE" ] && . "$ENVFILE"
sudo -S docker push "test-harbor.vzoom.com/library/evoserve:$VERSION" <<<"${SUDO_PASS:?set SUDO_PASS}"
