"""Start the course bridge and the arm monitor together:  ros2 launch g1_tools g1.launch.py"""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package="labready_g1", executable="g1_bridge", output="screen"),
        Node(package="g1_tools", executable="arm_monitor", output="screen",
             parameters=[{"limit_deg": 30.0}]),
    ])
