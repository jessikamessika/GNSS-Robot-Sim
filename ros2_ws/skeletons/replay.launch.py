"""Start the whole replay with one command:
    ros2 launch sim_bridge replay.launch.py
    ros2 launch sim_bridge replay.launch.py run:=urban_canyon_seed0
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    # Which export folder under /ws/data to replay. Change it from the command line.
    run = LaunchConfiguration("run")
    data = PathJoinSubstitution(["/ws/data", run])

    return LaunchDescription([
        DeclareLaunchArgument("run", default_value="outage_at_larkin_seed0"),
        Node(package="sim_bridge", executable="gnss_replay",
             parameters=[{"csv_path": PathJoinSubstitution([data, "gnss.csv"]),
                          "rate_hz": 1.0}]),
        # TODO: add a second Node(...) for odom_replay, pointing at odom.csv, rate 10.0.
        Node(package="sim_bridge", executable="odom_replay",
             parameters=[{"csv_path": PathJoinSubstitution([data, "odom.csv"]),
                          "rate_hz": 10.0}]),
        # Foxglove's websocket bridge, so you can watch it all in Foxglove (Session 5).
        Node(package="foxglove_bridge", executable="foxglove_bridge"),
    ])
