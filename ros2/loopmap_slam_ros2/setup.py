from glob import glob
from setuptools import find_packages, setup

package_name = "loopmap_slam_ros2"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.py")),
        (f"share/{package_name}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Emil Rofors",
    maintainer_email="emirof@gmail.com",
    description="ROS 2 Jazzy wrapper for real-time streaming interlaced LoopMap-SLAM.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "loopmap_slam_node = loopmap_slam_ros2.node:main",
        ],
    },
)
