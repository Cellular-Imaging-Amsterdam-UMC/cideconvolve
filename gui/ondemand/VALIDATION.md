# Validation — 11 November 2026

The clean local `main` checkout was one commit behind `origin/main` and was
fast-forwarded from `eae5c60` to `d29e740` before deployment work began. This
deployment was prepared and validated on that base.

## Source and launchers

- **14 tests passed** in the repository's Windows `deconvolve` Conda environment:
  optimized-backend selection, existing GUI ROI helpers, loading an image-provided
  extension, per-user state/default-path isolation, and distribution contents,
  permissions and checksums.
- **5 Linux launcher tests passed**, plus ShellCheck: read-only application mount,
  paths with spaces and percent signs, CPU caps, external X11 cookies/custom data
  mounts, exact comma-separated scheduler GPU visibility, GPU/CPU selection,
  headless test mode, exit-code propagation, temporary cleanup, error handling,
  desktop/menu installation and replacement of an old read-only shortcut.
- Distribution tests verify that private input/output directories, personal GUI
  state and local CUDA compilation caches are excluded.

## Linux environment

Build/acceptance host: Ubuntu 22.04 under WSL2, Apptainer 1.3.6, NVIDIA RTX A5000,
host driver 595.79. Container: Python 3.11.14 / Debian bookworm,
PyTorch 2.13.0+cu132, Qt 6.9.2 / PyQt6 6.9.1, NumPy 2.4.6,
BioIO 3.2.0, OMERO.py 5.23.0, ZeroC Ice 3.6.5 and VisPy 0.17.0.
All resolved Python packages/hashes are in `requirements.lock`; the image contains
`/opt/cideconvolve/installed-packages.txt`.

The existing `requirements_gui.txt` does not install OMERO.py itself and asks for
an unpublished Zeiss browser version. This deployment explicitly includes OMERO.py
and documents the clean upstream Zeiss source/wheel and version override under
`vendor/README.md` and `overrides.txt`.

## Built SIF and acceptance results

- `containers/cideconvolve-gui.sif`: **3,528,888,320 bytes**.
- SHA-256: `be16dd2cbb669e8c16490e45cde0f3a733bdaa6effd9224252811a192d4218cb`.
- Image `pip check`, full Qt/browser/OMERO imports and compiled-extension import
  passed. The SIF contains no private data or application checkout.
- The external-source self-test passed with offscreen Qt: all three CPU solvers,
  finite/nonnegative output, LZW OME-TIFF write/read (also through BioIO), chunked
  Zarr write/read, full GUI construction, icon and isolated per-user state.
- The same self-test passed as a normal user in **X11 + xfwm4 at 1920 × 1080**,
  with `--nv`, software OpenGL, the deployed dark palette and both 3D volumes
  rendered. GUI screenshots were visually inspected. No X11 authentication bypass
  was used. The existing GUI requires a minimum window size of 1645 × 700.
- GPU acceptance passed with PyTorch 2.13.0+cu132 / CUDA 13.2 on RTX A5000 (SM 8.6).
  FFT round-trip max absolute error: `3.5762786865234375e-07`. RL, RL+TV and
  sparse-Hessian each ran two synthetic iterations with **optimized_cuda** and
  returned correctly shaped, finite, nonnegative arrays.

WSL-specific validation required exposing its Windows driver bridge in addition
to standard `--nv`. The test used these environment settings:

```bash
CIDECONVOLVE_GPU=1 \
CIDECONVOLVE_BIND=/usr/lib/wsl:/usr/lib/wsl:ro \
APPTAINERENV_LD_LIBRARY_PATH=/usr/lib/wsl/lib \
bash gui/ondemand/start.sh --gpu-test
```

This test-only mount was not added to the Helios launcher. With this old local
Apptainer 1.3.6 installation, plain `--nv` saw no CUDA device under WSL; exposing
the WSL driver bridge made CUDA initialise and all tests pass. A native Linux HPC
uses its own host driver and standard Apptainer GPU passthrough.

## Target-cluster acceptance

### Follow-up: Helios 3D texture failure

On 11 November 2026 the real three-channel `DividingCellcrop.ome.tiff`
(three 25 × 271 × 303 volumes) reproduced a black 3D view / `GL_INVALID_ENUM`
on `gpu02` in an H100 NVL MIG desktop. The small original self-test still passed.
Targeted GL debugging located the error in the 3D texture path. PyOpenGL's
preferred host `libOpenGL.so` dispatch did not see the same current context as
Qt/VisPy's container `libGL.so.1`.

With both `libOpenGL.so` and `libOpenGL.so.0` temporarily directed to the
container's Mesa `libGL.so.1`, the same real-data probe rendered successfully
on the HPC without GL errors. Redirecting `.so.0` alone was insufficient because
the unversioned host `.so` is tried first. The launcher now supplies both aliases
in its private session directory in software mode, keeps container library
directories ahead of injected host libraries, and retains CUDA driver paths.
Native graphics mode is unchanged. The SIF checksum above remains valid.

- Eight Linux launcher tests and ShellCheck passed, including dispatch selection,
  native-mode isolation, extra CUDA driver paths and cleanup of the temporary aliases.
- The strengthened X11 self-test passed locally with three odd-sized volumes,
  matching Qt/VisPy and PyOpenGL context versions, and non-black 3D image assertions.
- All three optimized CUDA solvers and FFT acceptance passed locally with the
  updated launcher and the existing SIF.

The initial deployment was reported working before the 3D issue above was found.
Individual server/data checks and the target driver revision were not recorded.
For further installations or changes to the target node/driver:

1. Run `bash gui/ondemand/start.sh --self-test` and `--gpu-test` inside the intended
   allocated GPU remote desktop. Check both 2D/3D views with representative stacks.
2. Check actual OMERO login and reading, Leica/Zeiss/Nikon/Evident files, large-data
   memory/tiling, batch exports, and MP4/GIF export with permitted representative data.
3. Check L-drive authentication and group permissions on that desktop, and confirm
   the per-user shortcut survives a fresh session with the same shared install path.

These external-server, private-data and target-cluster checks are not covered by
the offline synthetic acceptance tests.
