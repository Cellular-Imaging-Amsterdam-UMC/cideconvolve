#!/usr/bin/env bash
# Reuse the current Open OnDemand desktop allocation; do not submit a Slurm job.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
usage() {
    echo 'Usage: start.sh [--movie | --self-test | --gpu-test | --help]'
    echo 'Environment: CIDECONVOLVE_SIF, CIDECONVOLVE_BIND, CIDECONVOLVE_CPUS'
    echo '             CIDECONVOLVE_GPU=auto|0|1, CIDECONVOLVE_GL=software|native'
}
mode=gui
gui_args=()
case "${1:-}" in
    '') ;;
    --movie) gui_args+=(--movie); shift;;
    --self-test) mode='self-test'; shift;;
    --gpu-test) mode='gpu-test'; shift;;
    -h|--help) usage; exit 0;;
    *) usage >&2; exit 2;;
esac
[[ "$#" == 0 ]] || { usage >&2; exit 2; }
if [[ "$mode" == gui && -z "${DISPLAY:-}" ]]; then
    echo 'Start this from a terminal inside the allocated OnDemand Remote Desktop.' >&2; exit 2
fi
command -v apptainer >/dev/null || { echo 'Apptainer is unavailable; load the cluster module if required.' >&2; exit 2; }
image="${CIDECONVOLVE_SIF:-$root/gui/ondemand/containers/cideconvolve-gui.sif}"
[[ -r "$image" ]] || { echo "SIF not found: $image. See gui/ondemand/README.md." >&2; exit 2; }
gpu="${CIDECONVOLVE_GPU:-auto}"
case "$gpu" in
    auto) gpu=0; if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then gpu=1; fi;;
    0|1) ;;
    *) echo 'CIDECONVOLVE_GPU must be auto, 0 or 1.' >&2; exit 2;;
esac
if [[ "$mode" == gpu-test && "$gpu" != 1 ]]; then
    echo 'GPU test requires an allocated NVIDIA GPU; use CIDECONVOLVE_GPU=1 if detection failed.' >&2; exit 2
fi
cpus="${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-1}}"
[[ "$cpus" =~ ^[1-9][0-9]*$ ]] || cpus=1
if [[ -n "${CIDECONVOLVE_CPUS:-}" ]]; then
    [[ "$CIDECONVOLVE_CPUS" =~ ^[1-9][0-9]*$ ]] || { echo 'CIDECONVOLVE_CPUS must be a positive integer.' >&2; exit 2; }
    if (( CIDECONVOLVE_CPUS < cpus )); then cpus="$CIDECONVOLVE_CPUS"; fi
fi
temp_base="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
[[ -d "$temp_base" && -w "$temp_base" ]] || { echo "Temporary directory unavailable: $temp_base" >&2; exit 2; }
state="$(mktemp -d "$temp_base/cideconvolve.XXXXXX")"
trap 'rm -rf -- "$state"' EXIT
mkdir -m 700 "$state/runtime"
cache="${XDG_CACHE_HOME:-$HOME/.cache}/cideconvolve"
config="${XDG_CONFIG_HOME:-$HOME/.config}/cideconvolve"
logs="${XDG_STATE_HOME:-$HOME/.local/state}/cideconvolve/logs"
mkdir -p -- "$cache" "$config" "$logs"
log="$logs/launcher-$(date +%Y%m%d-%H%M%S)-$$.log"
exec > >(tee -a "$log") 2>&1
echo "Log: $log"
echo "CPU threads: $cpus; GPU passthrough: $gpu; Slurm job: ${SLURM_JOB_ID:-not set}"
args=(exec --cleanenv --pwd /opt/cideconvolve/app
    --bind "$root:/opt/cideconvolve/app:ro"
    --bind "$state:$state" --bind "$cache:$cache" --bind "$config:$config")
if [[ "$gpu" == 1 ]]; then args+=(--nv); fi
for directory in /appdata /net/beegfs /net/cifs/prod1.umcinfra.nl/data /scratch /tmp/.X11-unix; do
    if [[ -d "$directory" ]]; then args+=(--bind "$directory:$directory"); fi
done
auth="${XAUTHORITY:-$HOME/.Xauthority}"
if [[ -f "$auth" ]]; then args+=(--bind "$auth:$auth:ro" --env "XAUTHORITY=$auth"); fi
if [[ -n "${CIDECONVOLVE_BIND:-}" ]]; then args+=(--bind "$CIDECONVOLVE_BIND"); fi
# Preserve the scheduler's GPU visibility restriction, including an empty value.
for variable in DISPLAY SLURM_JOB_ID SLURM_CPUS_PER_TASK SLURM_CPUS_ON_NODE SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU; do
    if [[ -v "$variable" ]]; then args+=(--env "$variable=${!variable}"); fi
done
# APPTAINERENV preserves comma-separated GPU lists without --env list parsing.
if [[ -v CUDA_VISIBLE_DEVICES ]]; then export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"; fi
if [[ "$gpu" == 0 ]]; then export APPTAINERENV_CUDA_VISIBLE_DEVICES=; fi
platform=xcb
if [[ "$mode" != gui && -z "${DISPLAY:-}" ]]; then platform=offscreen; fi
case "${CIDECONVOLVE_GL:-software}" in
    software)
        # --nv may inject the host's unversioned libOpenGL.so. PyOpenGL
        # prefers it over libGL.so.1, while Qt/VisPy use the container's
        # Mesa libGL. Mixing those dispatch libraries breaks 3D textures.
        # Targets resolve inside the Debian x86-64 SIF after the state bind.
        mkdir "$state/opengl"
        for name in libOpenGL.so libOpenGL.so.0; do
            ln -s /usr/lib/x86_64-linux-gnu/libGL.so.1 "$state/opengl/$name"
        done
        gl_libraries="$state/opengl:/usr/lib/x86_64-linux-gnu:/.singularity.d/libs"
        if [[ -n "${APPTAINERENV_LD_LIBRARY_PATH:-}" ]]; then
            gl_libraries+=":$APPTAINERENV_LD_LIBRARY_PATH"
        fi
        args+=(--env LIBGL_ALWAYS_SOFTWARE=1
            --env "LD_LIBRARY_PATH=$gl_libraries")
        ;;
    native) args+=(--env LIBGL_ALWAYS_SOFTWARE=0);;
    *) echo 'CIDECONVOLVE_GL must be software or native.' >&2; exit 2;;
esac
args+=(--env "QT_QPA_PLATFORM=$platform" --env QT_API=pyqt6 --env QT_X11_NO_MITSHM=1
    --env PYTHONNOUSERSITE=1 --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONUNBUFFERED=1
    --env PYTHONPATH=/opt/cideconvolve/lib --env CIDECONVOLVE_MAXIMIZED=1 --env CIDECONVOLVE_ONDEMAND=1
    --env "CIDECONVOLVE_STATE_DIR=$config" --env "XDG_RUNTIME_DIR=$state/runtime"
    --env "XDG_CACHE_HOME=$cache" --env "MPLCONFIGDIR=$cache/matplotlib" --env "TMPDIR=$state"
    --env "OMP_NUM_THREADS=$cpus" --env "OPENBLAS_NUM_THREADS=$cpus"
    --env "MKL_NUM_THREADS=$cpus" --env "NUMEXPR_NUM_THREADS=$cpus")
case "$mode" in
    gui) script=gui/gui_deconvolve_ci.py;;
    self-test) script=gui/ondemand/self_test.py;;
    gpu-test) script=docker/cuda_smoke.py;;
esac
apptainer "${args[@]}" "$image" python "/opt/cideconvolve/app/$script" "${gui_args[@]}"
