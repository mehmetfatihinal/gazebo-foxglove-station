from setuptools import find_packages, setup

package_name = "mergen_hardware"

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
    description="MERGENIYE firmware-agnostic hardware abstraction layer (HAL)",
    license="MIT",
    entry_points={
        "console_scripts": [
            "vehicle_bridge_node = mergen_hardware.vehicle_bridge_node:main",
        ],
    },
)
