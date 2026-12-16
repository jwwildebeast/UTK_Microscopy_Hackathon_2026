from aidic.calibration import pixel_size_for, SEM_UM_PER_PIXEL

def test_known_sem_file_returns_measured_value():
    assert pixel_size_for("Referenz oben.tif") == SEM_UM_PER_PIXEL
    assert pixel_size_for("Test 1634N oben.tif") == SEM_UM_PER_PIXEL

def test_unknown_file_returns_none():
    assert pixel_size_for("Referenz 2500 oben.bmp") is None
