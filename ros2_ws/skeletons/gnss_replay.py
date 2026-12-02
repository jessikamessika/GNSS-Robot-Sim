"""gnss_replay: publish the sim's GNSS fixes as sensor_msgs/NavSatFix, one per tick.

Skeleton for Session 3. Names and structure are fixed; fill in every TODO.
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

        # TODO 1: load the CSV into self.rows.
        # Hint: np.genfromtxt(csv_path, delimiter=",", names=True) gives a structured
        # array, so self.rows["lat_deg"] is the whole lat column and self.rows[i] is row i.
        # "nan" in the file becomes float nan automatically.
        self.rows = None
        self.i = 0  # index of the next row to publish

        # TODO 2: create the publisher.
        # Hint: self.create_publisher(<message type>, "<topic name>", 10)
        # Use topic "/gnss/fix". The 10 is a queue size; leave it.
        self.pub = None

        # TODO 3: create a timer that calls self.tick every 1 / rate_hz seconds.
        # Hint: self.create_timer(<period in seconds>, <function to call>)

        self.get_logger().info(f"Loaded {len(self.rows)} fixes from {csv_path}")

    def make_msg(self, row) -> NavSatFix:
        """Turn one CSV row into a NavSatFix. This is the part to think about."""
        msg = NavSatFix()

        # Header: when, and which sensor frame. Use the current ROS time for now
        # (Session 5 discusses sim time vs. wall time).
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "gnss"

        # TODO 4: status. Look back at the NavSatFix "menu" from Session 2.
        # - msg.status.service: which constellation. Use NavSatStatus.SERVICE_GPS.
        # - msg.status.status: if the row is an outage (lat is nan), what should a real
        #   receiver report? Otherwise, plain GNSS with no corrections is STATUS_FIX.
        # Hint: math.isnan(row["lat_deg"])

        # TODO 5: position. latitude, longitude, altitude (use 0.0 for altitude,
        # the sim is 2D). During an outage, keep the nan values: that's what the
        # NavSatFix comments say to do when there's no fix.

        # TODO 6: covariance. position_covariance is 9 numbers, a 3x3 matrix in
        # row order, units m², axes east / north / up.
        # - Your sim's sigma_m is a 1-sigma error in metres. What's the variance?
        # - Put it on the diagonal for east and north. For up, use a big number
        #   (e.g. (3 * sigma)²) since the sim says nothing about height.
        # - Off-diagonal: 0 (the sim's east and north errors are independent).
        # - Then set msg.position_covariance_type. Which of the 4 types fits
        #   "I know the variances but no correlations"?

        return msg

    def tick(self):
        """Called by the timer: publish the next row, stop at the end."""
        if self.i >= len(self.rows):
            self.get_logger().info("End of file, nothing left to publish.")
            # TODO 7 (small): stop the timer so this message prints only once.
            # Hint: keep the timer from TODO 3 in self.timer, then self.timer.cancel()
            return
        # TODO 8: build the message for row self.i, publish it, then move to the next row.


def main():
    rclpy.init()
    node = GnssReplay()
    try:
        rclpy.spin(node)  # keep running and calling tick() until Ctrl+C
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
