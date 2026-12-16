import numpy as np
from aidic.viz import overlay_field, plot_dic_result

def test_overlay_field_shape_and_dtype():
    img = np.random.default_rng(0).random((32, 32)).astype(np.float32)
    field = np.random.default_rng(1).normal(size=(32, 32)).astype(np.float32)
    out = overlay_field(img, field)
    assert out.shape == (32, 32, 3)
    assert out.dtype == np.uint8

def test_overlay_field_handles_nan():
    img = np.zeros((16, 16), dtype=np.float32)
    field = np.full((16, 16), np.nan, dtype=np.float32)
    out = overlay_field(img, field)
    assert np.isfinite(out).all()

def test_plot_dic_result_smoke():
    s = np.zeros((16, 16), dtype=np.float32)
    strain = {"exx": s, "eyy": s, "exy": s}
    fig = plot_dic_result(s, s, s, s, strain, s, runtime_ms=1.0)
    assert fig is not None

def test_plot_dic_result_includes_derived_strain_panels():
    s = np.zeros((16, 16), dtype=np.float32)
    strain = {"exx": s, "eyy": s, "exy": s}
    fig = plot_dic_result(s, s, s, s, strain, s, runtime_ms=1.0)
    titles = [ax.get_title() for ax in fig.axes]
    assert any("von mises" in t.lower() for t in titles)
    assert any("e1" in t.lower() for t in titles)
    assert any("e2" in t.lower() for t in titles)

def test_plot_dic_result_includes_physical_units_when_pixel_size_given():
    s = np.zeros((16, 16), dtype=np.float32)
    strain = {"exx": s, "eyy": s, "exy": s}
    fig = plot_dic_result(s, s, s, s, strain, s, runtime_ms=1.0, pixel_size=0.05)
    titles = [ax.get_title() for ax in fig.axes]
    assert any("µm" in t for t in titles)

def test_plot_dic_result_omits_physical_units_when_pixel_size_none():
    s = np.zeros((16, 16), dtype=np.float32)
    strain = {"exx": s, "eyy": s, "exy": s}
    fig = plot_dic_result(s, s, s, s, strain, s, runtime_ms=1.0)
    titles = [ax.get_title() for ax in fig.axes]
    assert not any("µm" in t for t in titles)
