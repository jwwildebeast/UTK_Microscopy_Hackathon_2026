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

def test_dic_field_summary_covers_every_plotted_field():
    from aidic.viz import dic_field_summary
    s = np.zeros((16, 16), dtype=np.float32)
    strain = {"exx": s, "eyy": s, "exy": s}
    rows = dic_field_summary(s, s, strain, s, pixel_size=0.5)
    names = [r["field"] for r in rows]
    assert names == ["u", "v", "exx", "eyy", "exy", "confidence", "e1 (principal)", "e2 (principal)",
                     "von Mises strain", "u", "v"]
    assert [r["unit"] for r in rows][-2:] == ["µm", "µm"]

def test_dic_field_summary_stats_and_strain_units():
    from aidic.viz import dic_field_summary
    u = np.arange(100, dtype=np.float32).reshape(10, 10)   # 0..99 px
    z = np.zeros_like(u)
    exx = np.full_like(u, 0.002)                            # 0.2 % uniaxial strain
    rows = {r["field"]: r for r in dic_field_summary(u, z, {"exx": exx, "eyy": z, "exy": z}, z)}
    assert rows["u"]["unit"] == "px"
    assert rows["u"]["min"] == 0 and rows["u"]["max"] == 99
    assert np.isclose(rows["u"]["mean"], 49.5) and np.isclose(rows["u"]["median"], 49.5)
    # strains are reported in microstrain
    assert rows["exx"]["unit"] == "µε" and np.isclose(rows["exx"]["mean"], 2000.0)
    assert np.isclose(rows["e1 (principal)"]["mean"], 2000.0)
    assert np.isclose(rows["e2 (principal)"]["mean"], 0.0)

def test_format_field_summary_prints_one_line_per_field():
    from aidic.viz import dic_field_summary, format_field_summary
    s = np.zeros((8, 8), dtype=np.float32)
    rows = dic_field_summary(s, s, {"exx": s, "eyy": s, "exy": s}, s)
    text = format_field_summary(rows)
    lines = text.splitlines()
    assert "median" in lines[0] and "p95" in lines[0]
    assert len([l for l in lines if l.strip().startswith(("u", "v", "exx", "eyy", "exy", "confidence", "e1", "e2", "von"))]) == 9

def test_format_field_summary_keeps_columns_separated_for_huge_values():
    from aidic.viz import format_field_summary
    row = {"field": "exx", "unit": "µε", "min": -12842099.19, "p5": -764891.5, "median": 3661.99,
           "mean": 18330.98, "p95": 800525.33, "max": 26409030.91, "std": 684789.96}
    line = format_field_summary([row]).splitlines()[-1]
    assert len(line.split()) == 2 + 7   # field, unit, 7 numbers -- none run together
