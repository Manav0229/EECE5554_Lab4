import os
import matplotlib.pyplot as plt

from read_rosbag2 import load_imu_from_bag
from mag_calibration import calibrate_mag
from imu_processing import (
    integrate_signal,
    heading_from_mag,
    heading_from_gyro,
    reconstruct_NE_from_forward_accel,
)

FIG_DIR = os.path.join("results", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def plot_circle(bag_dir: str, topic_name: str):
    t, accel, gyro, mag = load_imu_from_bag(bag_dir, topic_name)
    mag_cal, bias, scale = calibrate_mag(mag)

    # FIG 1: Mag N vs E, raw & calibrated
    plt.figure()
    plt.subplot(1, 2, 1)
    plt.scatter(mag[:, 0], mag[:, 1], s=2)
    plt.xlabel("Mag N (raw)")
    plt.ylabel("Mag E (raw)")
    plt.title("Circle – Mag N vs E (raw)")
    plt.subplot(1, 2, 2)
    plt.scatter(mag_cal[:, 0], mag_cal[:, 1], s=2)
    plt.xlabel("Mag N (cal)")
    plt.ylabel("Mag E (cal)")
    plt.title("Circle – Mag N vs E (calibrated)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig01_circle_mag_cal.png"))

    # FIG 2: Gyro X
    rot_x = integrate_signal(t, gyro[:, 0])
    plt.figure()
    plt.subplot(2, 1, 1)
    plt.plot(t, gyro[:, 0])
    plt.title("Circle – Gyro X rate")
    plt.xlabel("Time [s]")
    plt.ylabel("rad/s")
    plt.subplot(2, 1, 2)
    plt.plot(t, rot_x)
    plt.title("Circle – Integrated rotation X")
    plt.xlabel("Time [s]")
    plt.ylabel("rad")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig02_circle_gyro_x.png"))

    # FIG 3: Gyro Y
    rot_y = integrate_signal(t, gyro[:, 1])
    plt.figure()
    plt.subplot(2, 1, 1)
    plt.plot(t, gyro[:, 1])
    plt.title("Circle – Gyro Y rate")
    plt.xlabel("Time [s]")
    plt.ylabel("rad/s")
    plt.subplot(2, 1, 2)
    plt.plot(t, rot_y)
    plt.title("Circle – Integrated rotation Y")
    plt.xlabel("Time [s]")
    plt.ylabel("rad")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig03_circle_gyro_y.png"))

    # FIG 4: Gyro Z + mag heading
    rot_z = integrate_signal(t, gyro[:, 2])
    heading_mag = heading_from_mag(mag_cal)
    plt.figure()
    plt.subplot(3, 1, 1)
    plt.plot(t, gyro[:, 2])
    plt.title("Circle – Gyro Z rate")
    plt.xlabel("Time [s]")
    plt.ylabel("rad/s")
    plt.subplot(3, 1, 2)
    plt.plot(t, rot_z)
    plt.title("Circle – Integrated rotation Z")
    plt.xlabel("Time [s]")
    plt.ylabel("rad")
    plt.subplot(3, 1, 3)
    plt.plot(t, heading_mag)
    plt.title("Circle – Magnetometer heading")
    plt.xlabel("Time [s]")
    plt.ylabel("rad")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig04_circle_gyro_z_heading.png"))

    # FIG 5–7: Accel + velocity, X/Y/Z
    labels = ["X", "Y", "Z"]
    for i, lab in enumerate(labels):
        vel = integrate_signal(t, accel[:, i])
        plt.figure()
        plt.subplot(2, 1, 1)
        plt.plot(t, accel[:, i])
        plt.title(f"Circle – Accel {lab}")
        plt.xlabel("Time [s]")
        plt.ylabel("m/s²")
        plt.subplot(2, 1, 2)
        plt.plot(t, vel)
        plt.title(f"Circle – Velocity {lab}")
        plt.xlabel("Time [s]")
        plt.ylabel("m/s")
        plt.tight_layout()
        fig_num = 5 + i
        plt.savefig(os.path.join(FIG_DIR, f"fig0{fig_num}_circle_accel_{lab.lower()}.png"))

    # FIG 8: N vs E position using mag vs gyro heading
    N_mag, E_mag, _ = reconstruct_NE_from_forward_accel(t, accel[:, 0], heading_mag)
    heading_g = heading_from_gyro(t, gyro[:, 2])
    N_g, E_g, _ = reconstruct_NE_from_forward_accel(t, accel[:, 0], heading_g)

    plt.figure()
    plt.plot(E_mag, N_mag, label="Mag heading")
    plt.plot(E_g, N_g, label="Gyro heading")
    plt.title("Circle – N vs E position")
    plt.xlabel("E (relative)")
    plt.ylabel("N (relative)")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig08_circle_NE.png"))


def plot_square(bag_dir: str, topic_name: str):
    t, accel, gyro, mag = load_imu_from_bag(bag_dir, topic_name)
    mag_cal, bias, scale = calibrate_mag(mag)

    # FIG 9: Mag N vs E
    plt.figure()
    plt.subplot(1, 2, 1)
    plt.scatter(mag[:, 0], mag[:, 1], s=2)
    plt.xlabel("Mag N (raw)")
    plt.ylabel("Mag E (raw)")
    plt.title("Square – Mag N vs E (raw)")
    plt.subplot(1, 2, 2)
    plt.scatter(mag_cal[:, 0], mag_cal[:, 1], s=2)
    plt.xlabel("Mag N (cal)")
    plt.ylabel("Mag E (cal)")
    plt.title("Square – Mag N vs E (calibrated)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig09_square_mag_cal.png"))

    # FIG 10–12: Gyro X,Y,Z + heading
    rot_x = integrate_signal(t, gyro[:, 0])
    plt.figure()
    plt.subplot(2, 1, 1)
    plt.plot(t, gyro[:, 0])
    plt.title("Square – Gyro X rate")
    plt.xlabel("Time [s]")
    plt.ylabel("rad/s")
    plt.subplot(2, 1, 2)
    plt.plot(t, rot_x)
    plt.title("Square – Integrated rotation X")
    plt.xlabel("Time [s]")
    plt.ylabel("rad")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig10_square_gyro_x.png"))

    rot_y = integrate_signal(t, gyro[:, 1])
    plt.figure()
    plt.subplot(2, 1, 1)
    plt.plot(t, gyro[:, 1])
    plt.title("Square – Gyro Y rate")
    plt.xlabel("Time [s]")
    plt.ylabel("rad/s")
    plt.subplot(2, 1, 2)
    plt.plot(t, rot_y)
    plt.title("Square – Integrated rotation Y")
    plt.xlabel("Time [s]")
    plt.ylabel("rad")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig11_square_gyro_y.png"))

    rot_z = integrate_signal(t, gyro[:, 2])
    heading_mag = heading_from_mag(mag_cal)
    plt.figure()
    plt.subplot(3, 1, 1)
    plt.plot(t, gyro[:, 2])
    plt.title("Square – Gyro Z rate")
    plt.xlabel("Time [s]")
    plt.ylabel("rad/s")
    plt.subplot(3, 1, 2)
    plt.plot(t, rot_z)
    plt.title("Square – Integrated rotation Z")
    plt.xlabel("Time [s]")
    plt.ylabel("rad")
    plt.subplot(3, 1, 3)
    plt.plot(t, heading_mag)
    plt.title("Square – Magnetometer heading")
    plt.xlabel("Time [s]")
    plt.ylabel("rad")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig12_square_gyro_z_heading.png"))

    # FIG 13–15: Accel + velocity
    labels = ["X", "Y", "Z"]
    for i, lab in enumerate(labels):
        vel = integrate_signal(t, accel[:, i])
        plt.figure()
        plt.subplot(2, 1, 1)
        plt.plot(t, accel[:, i])
        plt.title(f"Square – Accel {lab}")
        plt.xlabel("Time [s]")
        plt.ylabel("m/s²")
        plt.subplot(2, 1, 2)
        plt.plot(t, vel)
        plt.title(f"Square – Velocity {lab}")
        plt.xlabel("Time [s]")
        plt.ylabel("m/s")
        plt.tight_layout()
        fig_num = 13 + i
        plt.savefig(os.path.join(FIG_DIR, f"fig{fig_num}_square_accel_{lab.lower()}.png"))

    # FIG 16: N vs E
    N_mag, E_mag, _ = reconstruct_NE_from_forward_accel(t, accel[:, 0], heading_mag)
    heading_g = heading_from_gyro(t, gyro[:, 2])
    N_g, E_g, _ = reconstruct_NE_from_forward_accel(t, accel[:, 0], heading_g)

    plt.figure()
    plt.plot(E_mag, N_mag, label="Mag heading")
    plt.plot(E_g, N_g, label="Gyro heading")
    plt.title("Square – N vs E position")
    plt.xlabel("E (relative)")
    plt.ylabel("N (relative)")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig16_square_NE.png"))


if __name__ == "__main__":
    # TODO: set these properly when you have time
    imu_topic = "/imu"  # change to your IMU topic, e.g. "/vectornav/imu"
    plot_circle("data/circle_2_0", imu_topic)
    plot_square("data/square_1_0", imu_topic)
    print("Figures written to results/figures/")
