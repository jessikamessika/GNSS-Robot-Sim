"""odom_replay: publish the sim's wheel odometry as nav_msgs/Odometry at 10 Hz.

A separate node from gnss_replay on purpose: on a real robot the wheel encoders and the
GNSS receiver are different devices with different drivers.
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry


def heading_to_quaternion(heading_rad):
    """Yaw angle -> quaternion (x, y, z, w) for a robot that only turns flat on the ground.
    Rotating by angle h about the vertical axis is (0, 0, sin(h/2), cos(h/2))."""
    return 0.0, 0.0, math.sin(heading_rad / 2), math.cos(heading_rad / 2)


def yaw_rates(t, heading):
    """Turn rate (rad/s) at each row, from consecutive headings.
    np.unwrap stops a jump from +pi to -pi looking like a full spin."""
    h = np.unwrap(heading)
    rate = np.zeros_like(h)
    rate[1:] = np.diff(h) / np.diff(t)
    return rate


class OdomReplay(Node):
    def __init__(self):
        super().__init__("odom_replay")
        self.declare_parameter("csv_path", "/ws/data/outage_at_larkin_seed0/odom.csv")
        self.declare_parameter("rate_hz", 10.0)
        csv_path = self.get_parameter("csv_path").value
        rate_hz = self.get_parameter("rate_hz").value

        self.rows = np.genfromtxt(csv_path, delimiter=",", names=True)
        # Turn rates for every row, computed once up front.
        self.rates = yaw_rates(self.rows["t_s"], self.rows["heading_rad"])
        self.i = 0

        self.pub = self.create_publisher(Odometry, "/odom", 10)

        self.timer = self.create_timer(1.0 / rate_hz, self.tick)
        self.get_logger().info(f"Loaded {len(self.rows)} odometry rows from {csv_path}")

    def make_msg(self, row, yaw_rate) -> Odometry:
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        # Odometry lives in two frames:
        # the pose is in "odom" (the drifting dead-reckoning world),
        # the velocity is in "base_link" (the robot's own body: x = forward).
        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_link"

        # Position stays at 0: wheels measure motion, not location; the filter integrates it.
        msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = heading_to_quaternion(row["heading_rad"])

        # Body-frame velocity: forward speed and turn rate. A wheeled robot has no sideways
        # or vertical speed (non-holonomic).
        msg.twist.twist.linear.x = row["speed_mps"]
        msg.twist.twist.angular.z = yaw_rate
        msg.twist.twist.linear.y = 0.0
        msg.twist.twist.linear.z = 0.0

        # 6x6 row-major covariances (x, y, z, roll, pitch, yaw). Twist: speed noise 0.05 m/s
        # (sim speed_noise), yaw rate 0.01. Pose: only yaw is meaningful (0.1, it drifts).
        # 1e3 on the diagonal = "don't use this axis".
        msg.twist.covariance = np.diag([0.05**2, 1e3, 1e3, 1e3, 1e3, 0.01]).flatten().tolist()
        msg.pose.covariance = np.diag([1e3, 1e3, 1e3, 1e3, 1e3, 0.1]).flatten().tolist()
        return msg

    def tick(self):
        if self.i >= len(self.rows):
            self.get_logger().info("End of file, nothing left to publish. Stopping timer.")
            self.timer.cancel()
        else:
            msg = self.make_msg(self.rows[self.i], self.rates[self.i])
            self.pub.publish(msg)
            self.i += 1


def main():
    rclpy.init()
    node = OdomReplay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
