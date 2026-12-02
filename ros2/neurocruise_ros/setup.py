from glob import glob

from setuptools import setup

package_name = "neurocruise_ros"

setup(
    name=package_name,
    version="0.4.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Blessed Efosa Jegbefumwen",
    description="ROS 2 wrapper for NeuroCruise ACC controllers",
    license="MIT",
    entry_points={"console_scripts": [
        "acc_controller = neurocruise_ros.controller_node:main",
        "acc_sim = neurocruise_ros.sim_node:main",
    ]},
)
