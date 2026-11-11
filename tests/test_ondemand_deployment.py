"""Shared read-only deployments must keep state outside the source tree."""
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile

from core.optimized_cuda import loader

ROOT = Path(__file__).resolve().parents[1]


def test_shared_image_extension_can_be_loaded_from_pythonpath(monkeypatch):
    expected = object()
    attempts = []

    def import_module(name):
        attempts.append(name)
        if name == "_optimized_cuda":
            return expected
        raise ModuleNotFoundError(name, name=name)

    monkeypatch.setattr(loader.importlib, "import_module", import_module)
    assert loader._load_prebuilt() is expected
    assert attempts == ["core._optimized_cuda", "cideconvolve_optimized_cuda", "_optimized_cuda"]


def test_gui_state_directory_override_and_default(tmp_path):
    code = (
        "import json, sys; sys.path.insert(0, sys.argv[1]); "
        "import gui_deconvolve_ci as g; "
        "print(json.dumps([str(g.LAST_SETTINGS_PATH), str(g.GUI_STATE_PATH)]))"
    )
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    override = tmp_path / "user config" / "cideconvolve"
    env["CIDECONVOLVE_STATE_DIR"] = str(override)
    for expected in (override, ROOT / "gui"):
        result = subprocess.run([sys.executable, "-c", code, str(ROOT / "gui")],
                                env=env, check=True, capture_output=True, text=True)
        paths = [Path(path) for path in json.loads(result.stdout)]
        assert all(path.parent == expected for path in paths)
        assert expected.is_dir()
        env.pop("CIDECONVOLVE_STATE_DIR", None)


def test_distribution_contains_runtime_and_excludes_local_state(tmp_path):
    image = tmp_path / "test.sif"
    image.write_bytes(b"fake image for packaging test")
    bundle = tmp_path / "deployment.tar"
    subprocess.run([sys.executable, str(ROOT / "gui/ondemand/build-bundle.py"),
                    str(bundle), "--image", str(image)], check=True, capture_output=True)
    with tarfile.open(bundle) as archive:
        names = archive.getnames()
        for name in ("gui/ondemand/start.sh", "gui/gui_deconvolve_ci.py", "gui/ci_dual_viewer.py",
                     "gui/ondemand/requirements.lock", "gui/ondemand/vendor/zeiss_browser_qt-0.1.0-py3-none-any.whl",
                     "core/optimized_cuda/loader.py", "gui/ondemand/containers/cideconvolve-gui.sif"):
            assert "cideconvolve/" + name in names
        assert archive.getmember("cideconvolve/gui/ondemand/start.sh").mode == 0o755
        forbidden = (".gui_deconvolve_state.json", ".last_settings.json", "__pycache__", "_build",
                     "/infolder/", "/localdata/", "/.git/", "/outfolder/")
        assert not any(part in name for name in names for part in forbidden)
        manifest = archive.extractfile("cideconvolve/SHA256SUMS").read().decode()
        for line in manifest.splitlines():
            checksum, relative = line.split("  ", 1)
            payload = archive.extractfile("cideconvolve/" + relative).read()
            assert hashlib.sha256(payload).hexdigest() == checksum
