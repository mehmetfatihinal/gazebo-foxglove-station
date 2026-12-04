from setuptools import find_packages, setup

package_name = "mergen_control"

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
    description="MERGENIYE command arbiter, PID, visual servo, and gamepad teleop",
    license="MIT",
    entry_points={
        "console_scripts": [
            "cmd_arbiter_node = mergen_control.cmd_arbiter_node:main",
            "joy_teleop_node = mergen_control.joy_teleop_node:main",
            "visual_servo_node = mergen_control.visual_servo_node:main",
        ],
    },
)
