# Full CIDeconvolve GUI on Open OnDemand

This deployment runs the existing **full PyQt6 GUI** (`gui/gui_deconvolve_ci.py`)
inside an Apptainer SIF in an already allocated Linux x86-64 remote desktop.
It includes the dual 2D/3D viewer, all three deconvolution methods, batch mode,
movie export, OMERO and Leica/Zeiss/Nikon/Evident browsers. It does not submit
another Slurm job. No runtime package downloads, Conda or compilation are needed.

The Python/CUDA environment and precompiled optimized backend live in the SIF.
The application source and resources stay **outside** it and are mounted read-only.
Code-only updates can retain a compatible image; dependency, CUDA extension source
or PyTorch changes require rebuilding and retesting the image.

## Install on Helios

Copy/extract the complete distribution into a persistent shared software location,
for example `/appdata/groups/mccf-amc/cimatlab/cideconvolve` (suggested, not installed
by this change). Keep the layout:

```text
cideconvolve/
    core/
    cideconvolve_io/
    gui/
        gui_deconvolve_ci.py
        ci_dual_viewer.py
        icon.svg
        ondemand/
            containers/cideconvolve-gui.sif
            start.sh
            install-desktop.sh
            ...
    docker/cuda_smoke.py
    docs/
    ...
```

For a distribution archive, extract it into the installation's parent directory,
then verify it from `cideconvolve/` with `sha256sum -c SHA256SUMS`.
Do not put datasets or results inside this shared installation.

1. Start an authorised **Remote Desktop (XFCE)** session in Helios Open OnDemand.
   For GPU deconvolution select a GPU-enabled desktop and request one GPU. Use
   your permitted account/QoS; available form options depend on the cluster.
   A starting allocation is 4 CPU cores, 32 GB RAM and 2 hours; large stacks can
   require substantially more host memory, GPU memory and time.
2. In a terminal **inside that desktop**, check `apptainer --version` and
   `nvidia-smi`. Load the cluster Apptainer module if needed. A normal login-node
   shell is not a remote desktop and should not run the analysis.
3. Run once per user:

   ```bash
   cd /appdata/groups/mccf-amc/cimatlab/cideconvolve
   bash gui/ondemand/install-desktop.sh --desktop
   ```

This creates a **CIDeconvolve** menu entry under **Applications → Science** and a
desktop icon, with executable permissions and XFCE trust metadata. The terminal
stays open for diagnostic output while the app runs. If XFCE still asks, select
**Allow Launching**. Rerun the installer if the installation path moves.
The shortcuts remain in the user's persistent home across desktop sessions.

Launch from the icon or terminal:

```bash
bash gui/ondemand/start.sh
# Also expose iteration MP4/GIF export controls:
bash gui/ondemand/start.sh --movie
```

The window starts maximized. Use a desktop resolution of **1920 × 1080** or larger;
the existing full GUI has a minimum window size of 1645 × 700.
An application-local dark palette keeps labels readable regardless of the XFCE theme.
Computation uses the selected backend in the GUI.
The launcher adds `--nv` when an NVIDIA GPU is detected and preserves the exact
`CUDA_VISIBLE_DEVICES` restriction from the scheduler. It never requests additional
GPUs. On a CPU desktop the same full GUI runs with CPU computation.

## Files, settings and rendering

Existing `/appdata`, `/net/beegfs`, `/net/cifs/prod1.umcinfra.nl/data`, `/scratch`
and the X11 socket are exposed. Home is mounted by Apptainer as usual. Open input
and output data using their **Linux paths**. For the L-drive, authenticate as
required by the desktop (`kinit "${USER}@AMSTERDAMUMC.UMCINFRA.NL"`) and use the
mounted `/net/cifs/prod1.umcinfra.nl/data/...` path.

```bash
CIDECONVOLVE_BIND=/other/data:/other/data bash gui/ondemand/start.sh
CIDECONVOLVE_SIF=/other/software/cideconvolve-gui.sif bash gui/ondemand/start.sh
```

User settings/history live in `~/.config/cideconvolve/`, caches in
`~/.cache/cideconvolve/`, and launcher logs in
`~/.local/state/cideconvolve/logs/`; standard XDG overrides are respected.
Temporary staging uses `SLURM_TMPDIR`, then `TMPDIR`, then `/tmp`, and is removed
when the launcher exits. CPU library threads are capped to the desktop's Slurm
CPU allocation. `CIDECONVOLVE_CPUS=2` can lower that cap.

Software OpenGL is the default for remote-desktop compatibility, including 3D
viewing; this does not disable CUDA computation. If your desktop provides working
native OpenGL, test `CIDECONVOLVE_GL=native bash gui/ondemand/start.sh` for faster
3D rendering. The launcher preserves X11 display cookies, including cookies outside
home. Do not bypass X11 authentication with `xhost +`.

In software mode the launcher keeps Qt/VisPy and PyOpenGL on the container's
Mesa dispatch library, including when `--nv` exposes host CUDA libraries.
This avoids the Helios `GL_INVALID_ENUM` / black 3D view caused by mixing host
`libOpenGL.so` with container `libGL.so.1`. Both the unversioned and `.so.0`
names are redirected in a temporary directory; CUDA remains enabled. This is
a launcher-only fix and works with the existing SIF. The optional
`OpenGL_accelerate` notice does not require installing another package.

## Acceptance tests

```bash
# Full window, 2D viewer, dependencies, settings, three CPU solvers and TIFF/Zarr I/O:
bash gui/ondemand/start.sh --self-test
# Inside an allocated GPU desktop: CUDA, FFT and all three optimized GPU solvers:
bash gui/ondemand/start.sh --gpu-test
```

Self-test uses offscreen Qt if no display is available and uses isolated temporary
settings. It makes no server connections and processes no private data. Real OMERO
login, vendor-file reading, large-volume memory behaviour and desktop performance
must also be checked with representative permitted datasets on the target cluster.
See [VALIDATION.md](VALIDATION.md) for measured local results and remaining checks.

The image follows the repository's `torch==2.13.0+cu132` environment (CUDA 13.2).
The optimized extension includes SM 8.6, 8.9, 9.0, 10.0 and 12.0 (+PTX for 12.0).
The host NVIDIA driver must support the container runtime. In particular, run the
GPU acceptance test on the intended Helios node/driver before promoting this image;
a local success does not establish compatibility with another node's driver.
`CIDECONVOLVE_GPU=0` forces CPU mode; `CIDECONVOLVE_GPU=1` explicitly enables `--nv`.

## Rebuild and distribute

Build on a Linux x86-64 machine with Apptainer, Internet access and ample temporary
space (allow roughly 40 GB). A GPU is not required to build. Non-root builds use
Apptainer `--fakeroot`, which needs administrator support; root builds work on a
separate build machine. Build scripts run from any directory:

```bash
mkdir -p /path/to/large/build-tmp
export APPTAINER_TMPDIR=/path/to/large/build-tmp
bash gui/ondemand/build-sif.sh
```

The build refuses to overwrite an existing SIF: use a new `CIDECONVOLVE_SIF` when
rebuilding, test it and then replace the shared image with apps closed. The build
checks image dependencies and runs the external GUI/CPU self-test. It writes a SIF
checksum; a GPU acceptance test is a separate required target-node check.

`requirements.lock` pins dependencies and hashes for Python 3.11 / Linux x86-64.
The Ice wheel is pinned to a Glencoe Linux release. The Zeiss wheel is included in
`vendor/` because this browser is not published on PyPI; [its provenance](vendor/README.md)
and the existing version-metadata discrepancy are documented. To refresh deliberately
with `uv`, run from the repository root:

```bash
uv pip compile gui/ondemand/requirements.in --override gui/ondemand/overrides.txt \
  --find-links ./gui/ondemand/vendor --python-version 3.11 \
  --python-platform x86_64-manylinux_2_28 --index-strategy unsafe-best-match \
  --generate-hashes --emit-index-url \
  --output-file gui/ondemand/requirements.lock
```

The base image tags are fixed; OS security packages resolve at build time.
The SIF SHA-256 identifies the actual binary. Its full installed-package list is
inside `/opt/cideconvolve/installed-packages.txt`.

Package a complete distribution from a Git checkout with Python 3.11+:

```bash
python gui/ondemand/build-bundle.py /path/to/new/cideconvolve-ondemand.tar
# An update archive that retains the exact matching existing SIF:
python gui/ondemand/build-bundle.py /path/to/new/cideconvolve-update.tar --source-only
```

Only application/deployment/docs files are collected; private data and personal
state are excluded. Archives include Linux executable permissions, `SHA256SUMS`
and `BUILD-INFO.json` (base commit, local changes and SIF checksum). SIFs and bundles
are excluded from Git. Close the app before updating shared code, then rerun both
acceptance tests and reinstall shortcuts if their location changed.

References: [Apptainer GPU support](https://apptainer.org/docs/user/latest/gpu.html),
[bind mounts](https://apptainer.org/docs/user/latest/bind_paths_and_mounts.html),
[Helios Open OnDemand](https://hg-aumc.gitlab.io/hpc-aumc/user-wiki/connecting/openondemand/).
