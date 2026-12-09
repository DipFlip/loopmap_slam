"""Launch file for the streaming LoopMap-SLAM ROS 2 Jazzy node."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    default_cfg = str(Path(get_package_share_directory("loopmap_slam_ros2")) / "config" / "default.yaml")
    return LaunchDescription(
        [
            DeclareLaunchArgument("params_file", default_value=default_cfg),
            DeclareLaunchArgument("image_topic", default_value="/camera/image_raw"),
            DeclareLaunchArgument("imu_topic", default_value=""),
            Node(
                package="loopmap_slam_ros2",
                executable="loopmap_slam_node",
                name="loopmap_slam_node",
                output="screen",
                parameters=[
                    LaunchConfiguration("params_file"),
                    {
                        "image_topic": LaunchConfiguration("image_topic"),
                        "imu_topic": LaunchConfiguration("imu_topic"),
                    },
                ],
            ),
        ]
    )
