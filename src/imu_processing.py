import numpy as np
from scipy.integrate import cumtrapz


def integrate_signal(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Cumulative integral of x(t) using trapezoidal rule.
    Output has same length as t, starting at 0.
    """
    if x.ndim == 1:
        return np.concatenate(([0.0], cumtrapz(x, t)))
    else:
        out = np.zeros_like(x)
        for i in range(x.shape[1]):
            out[1:, i] = cumtrapz(x[:, i], t)
        return out


def heading_from_mag(mag_cal: np.ndarray) -> np.ndarray:
    """
    Heading from calibrated magnetometer: atan2(E, N).
    Assuming:
        mag_cal[:,0] = N component
        mag_cal[:,1] = E component
    """
    mx = mag_cal[:, 0]
    my = mag_cal[:, 1]
    return np.arctan2(my, mx)


def heading_from_gyro(t: np.ndarray, gyro_z: np.ndarray) -> np.ndarray:
    """
    Integrate gyro Z (yaw rate) to get yaw heading.
    Assumes initial heading 0.
    """
    yaw = integrate_signal(t, gyro_z)
    return yaw


def reconstruct_NE_from_forward_accel(
    t: np.ndarray,
    accel_x: np.ndarray,
    heading: np.ndarray,
):
    """
    Build N & E trajectory from forward accel and heading.

    1) Integrate accel_x -> v_x
    2) Use v_x and dt to get forward distance
    3) Project distance with heading into N/E

    Returns:
        N: (N,) position north (relative)
        E: (N,) position east (relative)
        v_x: (N,) forward velocity
    """
    v_x = integrate_signal(t, accel_x)

    N = np.zeros_like(t)
    E = np.zeros_like(t)

    for k in range(1, len(t)):
        dt = t[k] - t[k - 1]
        ds = v_x[k] * dt
        N[k] = N[k - 1] + ds * np.cos(heading[k])
        E[k] = E[k - 1] + ds * np.sin(heading[k])

    return N, E, v_x
