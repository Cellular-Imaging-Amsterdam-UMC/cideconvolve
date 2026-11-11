"""Linux contract tests: exercise the Bash entry points with a fake Apptainer."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "Linux Bash required")
class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cideconvolve-launcher-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "shared software 100%"
        self.deploy = self.root / "gui" / "ondemand"
        self.deploy.mkdir(parents=True)
        for name in ("start.sh", "install-desktop.sh"):
            shutil.copyfile(SOURCE / name, self.deploy / name)
        (self.root / "gui" / "icon.svg").write_text("<svg/>")
        self.image = self.deploy / "containers" / "cideconvolve-gui.sif"
        self.image.parent.mkdir()
        self.image.touch()
        self.home = self.base / "home"
        self.home.mkdir()
        self.bin = self.base / "bin"
        self.bin.mkdir()
        self.capture = self.base / "capture.json"
        stub = self.bin / "apptainer"
        stub.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "ldpath=next((v.split('=',1)[1] for v in sys.argv if v.startswith('LD_LIBRARY_PATH=')), '')\n"
            "links={}\n"
            "if ldpath:\n"
            " for name in ('libOpenGL.so','libOpenGL.so.0'):\n"
            "  p=Path(ldpath.split(':')[0])/name\n"
            "  links[name]=os.readlink(p) if p.is_symlink() else None\n"
            "Path(os.environ['CAPTURE']).write_text(json.dumps({'args':sys.argv[1:],"
            "'visible':os.environ.get('APPTAINERENV_CUDA_VISIBLE_DEVICES'), 'links':links}))\n"
            "sys.exit(int(os.environ.get('CHILD_EXIT', '0')))\n"
        )
        stub.chmod(0o755)
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith(("CIDECONVOLVE_", "APPTAINER", "SLURM_", "XDG_"))}
        self.env.update(HOME=str(self.home), PATH=f"{self.bin}:{os.environ['PATH']}",
                        DISPLAY=":99", CAPTURE=str(self.capture), CIDECONVOLVE_GPU="0",
                        TMPDIR=str(self.base), SLURM_CPUS_PER_TASK="4")

    def run_script(self, name="start.sh", *args, **env):
        return subprocess.run(["bash", str(self.deploy / name), *args],
                              env={**self.env, **env}, capture_output=True, text=True)

    def captured(self):
        return json.loads(self.capture.read_text())

    def test_gui_paths_threads_mounts_and_cleanup(self):
        cookie = self.base / "outside home cookie"
        cookie.touch()
        result = self.run_script("start.sh", "--movie", XAUTHORITY=str(cookie),
                                 CIDECONVOLVE_CPUS="9", CIDECONVOLVE_BIND="/other:/other")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = self.captured()["args"]
        self.assertIn(f"{self.root}:/opt/cideconvolve/app:ro", args)
        self.assertIn(f"{cookie}:{cookie}:ro", args)
        self.assertIn("/other:/other", args)
        self.assertIn("OMP_NUM_THREADS=4", args)
        self.assertIn("--movie", args)
        self.assertNotIn("--nv", args)
        self.assertEqual(self.captured()["visible"], "")
        temp = next(value.split("=", 1)[1] for value in args if value.startswith("TMPDIR="))
        self.assertFalse(Path(temp).exists())

    def test_gpu_preserves_scheduler_visibility(self):
        result = self.run_script("start.sh", "--gpu-test", CIDECONVOLVE_GPU="1",
                                 CUDA_VISIBLE_DEVICES="GPU-first,GPU-second", CIDECONVOLVE_CPUS="2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.captured()["visible"], "GPU-first,GPU-second")
        self.assertIn("--nv", self.captured()["args"])
        self.assertIn("OMP_NUM_THREADS=2", self.captured()["args"])
        self.assertIn("/opt/cideconvolve/app/docker/cuda_smoke.py", self.captured()["args"])

    def test_offscreen_self_test_and_child_exit(self):
        result = self.run_script("start.sh", "--self-test", DISPLAY="", CHILD_EXIT="37")
        self.assertEqual(result.returncode, 37)
        self.assertIn("QT_QPA_PLATFORM=offscreen", self.captured()["args"])
        self.assertIn("/opt/cideconvolve/app/gui/ondemand/self_test.py", self.captured()["args"])

    def test_software_gl_uses_container_dispatch_with_gpu_still_enabled(self):
        result = self.run_script(CIDECONVOLVE_GPU="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        capture = self.captured()
        self.assertIn("--nv", capture["args"])
        self.assertEqual(capture["links"], {
            "libOpenGL.so": "/usr/lib/x86_64-linux-gnu/libGL.so.1",
            "libOpenGL.so.0": "/usr/lib/x86_64-linux-gnu/libGL.so.1",
        })
        ldpath = next(value.split("=", 1)[1] for value in capture["args"] if value.startswith("LD_LIBRARY_PATH="))
        self.assertTrue(ldpath.endswith(":/usr/lib/x86_64-linux-gnu:/.singularity.d/libs"))
        self.assertFalse(Path(ldpath.split(":")[0]).exists())

    def test_native_gl_does_not_override_dispatch_libraries(self):
        result = self.run_script(CIDECONVOLVE_GPU="1", CIDECONVOLVE_GL="native")
        self.assertEqual(result.returncode, 0, result.stderr)
        capture = self.captured()
        self.assertIn("--nv", capture["args"])
        self.assertIn("LIBGL_ALWAYS_SOFTWARE=0", capture["args"])
        self.assertFalse(any(value.startswith("LD_LIBRARY_PATH=") for value in capture["args"]))
        self.assertEqual(capture["links"], {})

    def test_software_gl_retains_explicit_extra_cuda_driver_path(self):
        result = self.run_script(CIDECONVOLVE_GPU="1", APPTAINERENV_LD_LIBRARY_PATH="/usr/lib/wsl/lib")
        self.assertEqual(result.returncode, 0, result.stderr)
        ldpath = next(value.split("=", 1)[1] for value in self.captured()["args"] if value.startswith("LD_LIBRARY_PATH="))
        self.assertTrue(ldpath.endswith(":/.singularity.d/libs:/usr/lib/wsl/lib"))
        self.assertIn("--nv", self.captured()["args"])

    def test_rejects_missing_display_image_and_invalid_options(self):
        cases = [(("--unknown",), {}), (("--movie", "extra"), {}), ((), {"DISPLAY": ""}),
                 ((), {"CIDECONVOLVE_CPUS": "0"}), ((), {"CIDECONVOLVE_GPU": "bad"}),
                 ((), {"CIDECONVOLVE_GL": "bad"}), (("--gpu-test",), {})]
        for args, env in cases:
            with self.subTest(args=args, env=env):
                self.assertEqual(self.run_script("start.sh", *args, **env).returncode, 2)
        self.image.unlink()
        self.assertEqual(self.run_script().returncode, 2)

    def test_shortcuts_and_refresh_readonly_desktop_copy(self):
        result = self.run_script("install-desktop.sh", "--desktop")
        self.assertEqual(result.returncode, 0, result.stderr)
        menu = self.home / ".local/share/applications/cideconvolve.desktop"
        desktop = self.home / "Desktop/cideconvolve.desktop"
        self.assertTrue(desktop.stat().st_mode & 0o100)
        text = menu.read_text()
        self.assertIn("100%%/gui/ondemand/start.sh", text)
        if shutil.which("desktop-file-validate"):
            subprocess.run(["desktop-file-validate", str(menu)], check=True)
        desktop.chmod(0o444)
        result = self.run_script("install-desktop.sh", "--desktop")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(menu.read_bytes(), desktop.read_bytes())
        self.assertTrue(desktop.stat().st_mode & 0o100)


if __name__ == "__main__":
    unittest.main()
