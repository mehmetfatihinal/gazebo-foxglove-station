from setuptools import find_packages, setup

package_name = "mergen_sensors"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="MERGENIYE",
    maintainer_email="fatih@mergeniye.local",
    description="MERGENIYE camera and Ping360 sonar ROS 2 sensor nodes",
    license="MIT",
    entry_points={
        "console_scripts": [
            "camera_node = mergen_sensors.camera_node:main",
            "ping360_node = mergen_sensors.ping360_node:main",
            "pinger_node = mergen_sensors.pinger_node:main",
        ],
    },
)
