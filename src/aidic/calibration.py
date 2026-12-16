SEM_UM_PER_PIXEL: float = 10.0 / 270.0


def pixel_size_for(filename: str) -> float | None:
    if "oben.tif" in filename.lower():
        return SEM_UM_PER_PIXEL
    return None
