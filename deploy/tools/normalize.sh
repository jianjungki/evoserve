#!/usr/bin/env bash
# apply_patch and PowerShell Set-Content write CRLF on the mounted Windows drive.
# A CRLF shebang or `set -u` line fails inside Linux, so strip CR from every
# shell script before running it.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
sed -i 's/\r$//' "$HERE"/*.sh "$HERE"/../run-evolve.sh
echo "normalized shell scripts in $HERE"

if [ "${1:-}" = "--check" ]; then
  for script in "$HERE"/*.sh "$HERE"/../run-evolve.sh; do
    bash -n "$script"
  done
  echo "all shell scripts parse"
fi
