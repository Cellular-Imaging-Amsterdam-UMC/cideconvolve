# Bundled Zeiss browser

`zeiss_browser_qt-0.1.0-py3-none-any.whl` was built without dependency changes
from the clean local/upstream `zeiss-browser-qt` source at commit
`68cd3462b18818c21e69a679beba00361e17d3bb`:
https://github.com/Cellular-Imaging-Amsterdam-UMC/zeiss-browser-qt

License: Apache-2.0 (included in the wheel). The upstream package manifest
declares **0.1.0**, although the existing editable environment reports 0.4.0
and `requirements_gui.txt` asks for >=0.4.0. There is no public PyPI release.
`overrides.txt` records this packaging discrepancy explicitly. The wheel contains
the same source used by the local GUI; it needs no GitHub access on the HPC.
The wheel SHA-256 is pinned in `requirements.lock`.

To refresh after an intentional upstream change, build a new wheel with
`python -m pip wheel --no-deps --wheel-dir gui/ondemand/vendor /path/to/zeiss-browser-qt`,
update this provenance and the override, then regenerate the lock and SIF.
