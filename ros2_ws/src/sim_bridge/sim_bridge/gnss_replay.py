"""gnss_replay: publish the sim's GNSS fixes as sensor_msgs/NavSatFix, one per tick.

Run (inside the container, after colcon build + source):
    ros2 run sim_bridge gnss_replay
    ros2 run sim_bridge gnss_replay --ros-args -p csv_path:=/ws/data/urban_canyon_seed0/gnss.csv
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import NavSatFix, NavSatStatus


class GnssReplay(Node):
    def __init__(self):
        super().__init__("gnss_replay")  # the node's name in `ros2 node list`

        # Parameters: settings you can change from the command line without editing code.
        self.declare_parameter("csv_path", "/ws/data/outage_at_larkin_seed0/gnss.csv")
        self.declare_parameter("rate_hz", 1.0)
        csv_path = self.get_parameter("csv_path").value
        rate_hz = self.get_parameter("rate_hz").value

        # Structured array: self.rows["lat_deg"] is a column; "nan" rows are GNSS outages.
        self.rows = np.genfromtxt(csv_path, delimiter=",", names=True)
        self.i = 0  # index of the next row to publish

        self.pub = self.create_publisher(NavSatFix, "/gnss/fix", 10)

        self.timer = self.create_timer(1.0 / rate_hz, self.tick)
        self.get_logger().info(f"Loaded {len(self.rows)} fixes from {csv_path}")

    def make_msg(self, row) -> NavSatFix:
        """Turn one CSV row into a NavSatFix."""
        msg = NavSatFix()

        # Stamped with wall-clock ROS time (not sim time) for live replay.
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "gnss"

        # Outage rows report NO_FIX with nan position, as the NavSatFix spec asks.
        msg.status.service = NavSatStatus.SERVICE_GPS
        if math.isnan(row["lat_deg"]):
            msg.status.status = NavSatStatus.STATUS_NO_FIX
            msg.position_covariance_type = NavSatFix.COVARIANCE_TYPE_UNKNOWN
        else:
            msg.status.status = NavSatStatus.STATUS_FIX

        msg.latitude = row["lat_deg"]
        msg.longitude = row["lon_deg"]
        msg.altitude = 0.0

        # Diagonal ENU covariance (m²) from the sim's 1-sigma error. The sim is 2D,
        # so "up" gets a deliberately loose 3-sigma variance; east/north errors are independent.
        position_covariance = np.zeros((3, 3))
        sigma = row["sigma_m"]
        position_covariance[0, 0] = sigma ** 2  # east variance
        position_covariance[1, 1] = sigma ** 2  # north variance
        position_covariance[2, 2] = (3 * sigma) ** 2  # up variance
        msg.position_covariance = position_covariance.flatten().tolist()
        msg.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN

        return msg

    def tick(self):
        """Called by the timer: publish the next row, stop at the end."""
        if self.i >= len(self.rows):
            self.get_logger().info("End of file, nothing left to publish. Stopping timer.")
            self.timer.cancel()
            return
        row = self.rows[self.i]
        msg = self.make_msg(row)
        self.pub.publish(msg)
        self.i += 1


def main():
    rclpy.init()
    node = GnssReplay()
    try:
        rclpy.spin(node)  # keep running and calling tick() until Ctrl+C
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
