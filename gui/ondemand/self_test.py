"""Offline acceptance test for the real full GUI and small synthetic CPU jobs."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "gui"), str(ROOT)]


def main() -> int:
    # Never alter a user's saved settings while testing.
    with tempfile.TemporaryDirectory(prefix="cideconvolve-test-") as directory:
        os.environ["CIDECONVOLVE_STATE_DIR"] = str(Path(directory) / "settings")
        import numpy as np
        import tifffile
        import zarr
        from PyQt6.QtWidgets import QApplication
        from gui_deconvolve_ci import DeconvolveCIWindow, _load_app_icon, _import_browser_dialog, _BROWSER_VENDOR_KEYS
        from omero_browser_qt import (
            LoginDialog, OmeroBrowserDialog, OmeroGateway, PyramidTileProvider,
            RegularImagePlaneProvider, get_image_metadata, is_large_image,
        )
        from core.deconvolve_ci import ci_rl_deconvolve, ci_sparse_hessian_deconvolve

        modules = (
            "torch", "Ice", "omero", "bioio", "bioio_ome_tiff", "bioio_ome_zarr",
            "bioio_czi", "bioio_nd2", "vispy", "OpenGL", "imageio_ffmpeg",
            "leica_browser_qt", "zeiss_browser_qt", "nikon_browser_qt",
            "evident_browser_qt", "omero_browser_qt", "_optimized_cuda",
        )
        for module in modules:
            importlib.import_module(module)
        for vendor in _BROWSER_VENDOR_KEYS:
            assert _import_browser_dialog(vendor) is not None
        app = QApplication.instance() or QApplication([])
        app.setApplicationName("CIDeconvolve self-test")
        from gui.ondemand.appearance import configure_application
        configure_application(app)
        assert not _load_app_icon().isNull(), "Application icon is missing"
        z, y, x = np.mgrid[-2:3, -4:5, -4:5]
        psf = np.exp(-(z*z / 2 + y*y / 4 + x*x / 4)).astype(np.float32)
        psf /= psf.sum()
        image = np.full((9, 32, 32), 4, dtype=np.float32)
        image[4, 16, 16] = 100
        results = {}
        common = dict(niter=2, backend="cpu", device="cpu", tiling="none", convergence="fixed")
        for name, solver, extra in (
            ("ci_rl", ci_rl_deconvolve, {}),
            ("ci_rl_tv", ci_rl_deconvolve, {"tv_lambda": 1e-4}),
            ("ci_sparse_hessian", ci_sparse_hessian_deconvolve, {}),
        ):
            result = solver(image, psf, **common, **extra)["result"]
            assert result.shape == image.shape and np.isfinite(result).all()
            assert result.min() >= 0
            results[name] = "finite nonnegative CPU result"
        path = Path(directory) / "test.ome.tiff"
        tifffile.imwrite(path, result, ome=True, metadata={"axes": "ZYX"}, compression="lzw")
        np.testing.assert_array_equal(tifffile.imread(path), result)
        from bioio import BioImage
        np.testing.assert_array_equal(BioImage(path).data.squeeze(), result)
        zpath = Path(directory) / "test.zarr"
        array = zarr.open_array(str(zpath), mode="w", shape=result.shape, chunks=(3, 16, 16), dtype="float32")
        array[:] = result
        np.testing.assert_array_equal(zarr.open_array(str(zpath), mode="r")[:], result)
        window = DeconvolveCIWindow(movie_available=True)
        try:
            window.showMaximized()
            app.processEvents()
            # Multiple odd-sized volumes exercise the texture upload path used
            # by real microscopy files, beyond the small solver fixture.
            volume = np.pad(image, ((1, 1), (0, 3), (0, 5)))
            preview = np.pad(result, ((1, 1), (0, 3), (0, 5)))
            channels = [np.roll(volume, offset, axis=1) for offset in (0, 4, 8)]
            outputs = [np.roll(preview, offset, axis=1) for offset in (0, 4, 8)]
            window._viewer.set_input_data(channels, {"size_t": 1, "size_z": 11, "size_c": 3})
            window._viewer.set_preview_result(0, outputs)
            app.processEvents()
            assert not window.grab().isNull(), "GUI render failed"
            assert window.isMaximized()
            capture = os.environ.get("CIDECONVOLVE_TEST_CAPTURE")
            if capture:
                assert window.grab().save(capture + "-2d.png")
            rendering = "2D (offscreen)"
            opengl = None
            if app.platformName() == "xcb":
                window._viewer._view_selector.setCurrentText("3D Both")
                app.processEvents()
                assert window._viewer._mode_combo.currentText() == "3D"
                from OpenGL import GL
                from vispy.gloo import gl
                window._viewer._input_pane._vispy_canvas.set_current()
                qt_version = gl.glGetParameter(gl.GL_VERSION)
                pygl_version = GL.glGetString(GL.GL_VERSION)
                assert pygl_version, "PyOpenGL cannot see Qt's current context; check host/container GL libraries"
                assert pygl_version.decode() == qt_version, "Qt/VisPy and PyOpenGL use different GL contexts"
                opengl = {"version": qt_version, "renderer": gl.glGetParameter(gl.GL_RENDERER)}
                views = window._viewer.current_view_images()
                assert all(not image.isNull() for image in views.values()), "3D OpenGL rendering failed"
                from PyQt6.QtGui import QImage
                for image in views.values():
                    rgba = image.convertToFormat(QImage.Format.Format_RGBA8888)
                    pixels = rgba.bits()
                    pixels.setsize(rgba.sizeInBytes())
                    rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(rgba.height(), rgba.width(), 4)[..., :3]
                    assert rgb.max() > 0, "3D render is entirely black"
                rendering = "2D and both 3D OpenGL volumes (X11)"
                if capture:
                    assert window.grab().save(capture + "-3d.png")
            window._save_gui_state()
            settings = Path(os.environ["CIDECONVOLVE_STATE_DIR"]) / ".gui_deconvolve_state.json"
            assert settings.is_file(), "Per-user state was not saved"
        finally:
            window.close()
            app.processEvents()
        print(json.dumps({"dependencies": list(modules), "solvers": results,
                          "gui": "full window, dual viewer, movie controls, maximized, icon, state",
                          "rendering": rendering,
                          "opengl": opengl,
                          "io": "LZW OME-TIFF and chunked Zarr round trips"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
