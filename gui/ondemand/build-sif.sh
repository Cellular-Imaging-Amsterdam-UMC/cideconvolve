#!/usr/bin/env bash
# Run on a Linux x86-64 build machine, not on a cluster login node.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
[[ "${1:-}" == '' ]] || { echo 'Usage: build-sif.sh (configure CIDECONVOLVE_SIF via environment)' >&2; exit 2; }
command -v apptainer >/dev/null || { echo 'Install Apptainer on the Linux build machine.' >&2; exit 2; }
[[ "$(uname -m)" == x86_64 ]] || { echo 'This image targets Linux x86-64.' >&2; exit 2; }
image="${CIDECONVOLVE_SIF:-$root/gui/ondemand/containers/cideconvolve-gui.sif}"
# Resolve relative overrides before changing directories in future callers.
[[ "$image" == /* ]] || image="$root/$image"
[[ ! -e "$image" ]] || { echo "Refusing to overwrite $image; choose a new CIDECONVOLVE_SIF." >&2; exit 2; }
mkdir -p -- "$(dirname -- "$image")"
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${TMPDIR:-/tmp}}"
[[ -d "$APPTAINER_TMPDIR" && -w "$APPTAINER_TMPDIR" ]] || { echo 'APPTAINER_TMPDIR must exist and be writable.' >&2; exit 2; }
args=(build)
if [[ "$(id -u)" != 0 ]]; then args+=(--fakeroot); fi
apptainer "${args[@]}" "$image" gui/ondemand/cideconvolve.def
DISPLAY='' CIDECONVOLVE_SIF="$image" CIDECONVOLVE_GPU=0 bash gui/ondemand/start.sh --self-test
sha256sum "$image" > "$image.sha256"
echo "Built and CPU/Qt tested: $image"
echo 'On the target GPU desktop also run: bash gui/ondemand/start.sh --gpu-test'
