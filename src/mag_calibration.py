import numpy as np


def calibrate_mag(mag: np.ndarray):
    """
    Simple magnetometer calibration:
    - subtract mean (hard-iron)
    - divide by std per axis (soft-iron approximation)
    """
    bias = np.mean(mag, axis=0)
    centered = mag - bias
    scale = 1.0 / np.std(centered, axis=0)
    mag_cal = centered * scale
    return mag_cal, bias, scale
