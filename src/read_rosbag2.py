import numpy as np

import rosbag2_py
from rclpy.serialization import deserialize_message

# TODO: change this to your actual IMU message type
# Example: from custom_msg.msg import Vectornav
from custom_msg.msg import Vectornav  # <-- change this line if needed


def load_imu_from_bag(bag_dir: str, topic_name: str):
    """
    Load IMU data (accel, gyro, mag) from a rosbag2 directory.

    Returns:
        t      : (N,)   time [s], starting at 0
        accel  : (N,3)  ax, ay, az
        gyro   : (N,3)  gx, gy, gz
        mag    : (N,3)  mx, my, mz
    """

    storage_options = rosbag2_py.StorageOptions(
        uri=bag_dir,
        storage_id="mcap",
    )
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )

    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)

    times = []
    accel = []
    gyro = []
    mag = []

    while reader.has_next():
        topic, data, t = reader.read_next()

        if topic != topic_name:
            continue

        msg = deserialize_message(data, Vectornav)

        # TODO: change these field names if your msg is different
        ax = msg.accel.x
        ay = msg.accel.y
        az = msg.accel.z

        gx = msg.gyro.x
        gy = msg.gyro.y
        gz = msg.gyro.z

        mx = msg.mag.x
        my = msg.mag.y
        mz = msg.mag.z

        times.append(t * 1e-9)  # ns → s
        accel.append([ax, ay, az])
        gyro.append([gx, gy, gz])
        mag.append([mx, my, mz])

    t_arr = np.array(times)
    accel_arr = np.array(accel)
    gyro_arr = np.array(gyro)
    mag_arr = np.array(mag)

    # start time at 0
    t_arr = t_arr - t_arr[0]

    return t_arr, accel_arr, gyro_arr, mag_arr


if __name__ == "__main__":
    bag_dir = "data/circle_2_0"      # folder with metadata.yaml
    topic_name = "/imu"              # <-- change to your IMU topic

    t, accel, gyro, mag = load_imu_from_bag(bag_dir, topic_name)

    print("Time shape :", t.shape)
    print("Accel shape:", accel.shape)
    print("Gyro shape :", gyro.shape)
    print("Mag shape  :", mag.shape)

