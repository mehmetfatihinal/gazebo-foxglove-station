from setuptools import find_packages, setup

package_name = "mergen_perception"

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
    description="MERGENIYE lane detection (dark & red-black) and YOLOv8/BoT-SORT target detection",
    license="MIT",
    entry_points={
        "console_scripts": [
            "lane_detector_node = mergen_perception.lane_detector_node:main",
            "target_detector_node = mergen_perception.target_detector_node:main",
            "gorev2_vision_node = mergen_perception.gorev2_vision_node:main",
        ],
    },
)
