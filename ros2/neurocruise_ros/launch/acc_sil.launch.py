"""Software-in-the-loop: NeuroCruise controller + simulator.

    ros2 launch neurocruise_ros acc_sil.launch.py controller:=mpc_gru scenario:=hard_brake
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("controller", default_value="mpc_cv"),
        DeclareLaunchArgument("scenario", default_value="hard_brake"),
        DeclareLaunchArgument("models_dir", default_value=""),
        Node(package="neurocruise_ros", executable="acc_sim", name="neurocruise_sim", output="screen",
             parameters=[{"scenario": LaunchConfiguration("scenario")}]),
        Node(package="neurocruise_ros", executable="acc_controller", name="neurocruise_acc", output="screen",
             parameters=[{"controller": LaunchConfiguration("controller"),
                          "models_dir": LaunchConfiguration("models_dir")}]),
    ])
