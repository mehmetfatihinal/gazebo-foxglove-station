from glob import glob
import os
from setuptools import find_packages, setup

package_name = "mergen_sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "worlds"), glob("worlds/*.sdf")),
        (os.path.join("share", package_name, "config"), glob("config/*")),
        (os.path.join("share", package_name, "meshes", "anomalies"), glob("meshes/anomalies/*.stl")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="MERGENIYE",
    maintainer_email="fatih@mergeniye.local",
    description="MERGENIYE 3D Gazebo Fortress underwater pool simulation",
    license="MIT",
    entry_points={
        "console_scripts": [
            "gz_vehicle_adapter_node = mergen_sim.gz_vehicle_adapter_node:main",
        ],
    },
)
