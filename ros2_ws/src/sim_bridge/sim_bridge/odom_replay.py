"""odom_replay: publish the sim's wheel odometry as nav_msgs/Odometry at 10 Hz.

Session 4 skeleton. A separate node from gnss_replay on purpose: on a real robot the
wheel encoders and the GNSS receiver are different devices with different drivers.
Fill in every TODO. You've done most of these moves already in gnss_replay.
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry


def heading_to_quaternion(heading_rad):
    """Yaw angle -> quaternion (x, y, z, w) for a robot that only turns flat on the ground.
    Given, not a TODO: rotating by angle h about the vertical axis is (0, 0, sin(h/2), cos(h/2))."""
    return 0.0, 0.0, math.sin(heading_rad / 2), math.cos(heading_rad / 2)


def yaw_rates(t, heading):
    """Turn rate (rad/s) at each row, from consecutive headings. Given, not a TODO.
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

        # TODO 1: load odom.csv into self.rows (same as gnss_replay).
        self.rows = np.genfromtxt(csv_path, delimiter=",", names=True)
        # Turn rates for every row, computed once up front.
        self.rates = yaw_rates(self.rows["t_s"], self.rows["heading_rad"])
        self.i = 0

        # TODO 2: publisher for Odometry on topic "/odom".
        self.pub = self.create_publisher(Odometry, "/odom", 10)

        # TODO 3: timer calling self.tick every 1 / rate_hz seconds, kept in self.timer.
        self.timer = self.create_timer(1.0 / rate_hz, self.tick)
        self.get_logger().info(f"Loaded {len(self.rows)} odometry rows from {csv_path}")

    def make_msg(self, row, yaw_rate) -> Odometry:
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        # Odometry lives in two frames (Session 6 explains):
        # the pose is in "odom" (the drifting dead-reckoning world),
        # the velocity is in "base_link" (the robot's own body: x = forward).
        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_link"

        # TODO 4: orientation. Use heading_to_quaternion(row["heading_rad"]) and put the
        # 4 numbers into msg.pose.pose.orientation.x / .y / .z / .w
        # (We leave msg.pose.pose.position at 0: the wheels don't know where you are,
        #  only how you're moving. A filter integrates that later.)
        msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = heading_to_quaternion(row["heading_rad"])

        # TODO 5: velocity, in the robot's body frame.
        # - msg.twist.twist.linear.x = forward speed (which column?)
        # - msg.twist.twist.angular.z = turn rate (the yaw_rate argument)
        # Think: why is linear.y always 0 for a wheeled robot driving forward?
        msg.twist.twist.linear.x = row["speed_mps"]
        msg.twist.twist.angular.z = yaw_rate
        msg.twist.twist.linear.y = 0.0 # because the robot is driving forward, there is no lateral speed
        msg.twist.twist.linear.z = 0.0 # because the robot is driving forward, there is no vertical speed
        
        # TODO 6: covariances. Both are float64[36]: a 6x6 matrix, row-major, in the order
        # x, y, z, roll, pitch, yaw. Same flatten idea as NavSatFix, just bigger.
        # - twist covariance: speed noise is ~0.05 m/s (sim's speed_noise), so put
        #   0.05**2 at [x, x]. Put 0.01 at [yaw, yaw] (turn-rate noise, a guess).
        #   Put a big number (1e3) on the other 4 diagonals: "don't use these".
        # - pose covariance: we only fill orientation, and it drifts, so put 0.1 at
        #   [yaw, yaw] and 1e3 on the other 5 diagonals.
        # Hint: np.diag([...]).flatten().tolist(). Which index is [yaw, yaw] in the flat list?
        msg.twist.covariance = np.diag([0.05**2, 1e3, 1e3, 1e3, 1e3, 0.01]).flatten().tolist()
        msg.pose.covariance = np.diag([1e3, 1e3, 1e3, 1e3, 1e3, 0.1]).flatten().tolist()
        return msg

    def tick(self):
        # TODO 7: same pattern as gnss_replay: stop at the end, otherwise build the
        # message for row self.i (pass self.rates[self.i] too), publish, advance.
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
