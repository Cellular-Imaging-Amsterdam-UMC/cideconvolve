import numpy as np
from cideconvolve_io.ome_zarr_io import _write_ome_xml_metadata
from cideconvolve_io.streaming import _parse_ome_xml_sidecar


def test_distinct_immersion_sample_and_pinhole_values(tmp_path):
    meta = dict(na=1.3, refractive_index=1.515, sample_refractive_index=1.38, time_step_seconds=7.5,
                pixel_size_x=.08, pixel_size_y=.14, pixel_size_z=.35, microscope_type="confocal",
                channels=[dict(name="GFP", excitation_wavelength=488, emission_wavelength=509, pinhole_airy_units=.9),
                          dict(name="DAPI", excitation_wavelength=405, emission_wavelength=461, pinhole_airy_units=1.2)])
    _write_ome_xml_metadata(tmp_path, meta, (2, 2, 3, 64, 80), np.dtype("float32"), "Test")
    saved = _parse_ome_xml_sidecar(tmp_path)
    assert saved["channel_names"] == ["GFP", "DAPI"]
    for key in meta.keys() - {"channels"}:
        assert saved[key] == meta[key]
    for ch, expected in zip(saved["channels"], meta["channels"]):
        for key in ("excitation_wavelength", "emission_wavelength", "pinhole_airy_units"):
            assert ch[key] == expected[key]


def test_missing_singleton_axes_and_time_subset():
    from cideconvolve_io.ome_zarr_io import expand_image_axes
    from types import SimpleNamespace
    from cideconvolve_io.streaming import TimepointSubsetRegionSource
    array = np.arange(60).reshape(3, 4, 5)
    source = expand_image_axes(array, {"multiscales": [{"axes": ["t", "y", "x"]}]})
    assert source.shape == (3, 1, 1, 4, 5)
    np.testing.assert_array_equal(source[:, 0, 0], array)
    full = SimpleNamespace(shape=source.shape, metadata={"time_step_seconds": 7.5})
    assert TimepointSubsetRegionSource(full, [0, 2]).metadata["time_step_seconds"] == 15
    assert full.metadata["time_step_seconds"] == 7.5
