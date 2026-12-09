#!/usr/bin/env bash
set -eu
DTOP=/mnt/c/Users/Administrator/Documents/Codex/2026-12-07/bang/tkcc-infrarsi-repro
cd "$DTOP"
VERSION="${VERSION:-0.1.15}"
ENVFILE="${EVOSERVE_ENV:-$HOME/.evoserve_deploy_env}"
[ -r "$ENVFILE" ] && . "$ENVFILE"
sudo -S docker build \
  --platform linux/amd64 \
  -t "test-harbor.vzoom.com/library/evoserve:$VERSION" \
  -f deploy/Dockerfile "$@" . <<<"${SUDO_PASS:?set SUDO_PASS}"
