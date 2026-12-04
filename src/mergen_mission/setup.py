from setuptools import find_packages, setup

package_name = "mergen_mission"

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
    description="MERGENIYE autonomous mission state machines (lane track, patrol, open water buoy)",
    license="MIT",
    entry_points={
        "console_scripts": [
            "mission_manager_node = mergen_mission.mission_manager_node:main",
            "referee_ui_node = mergen_mission.referee_ui_node:main",
        ],
    },
)
