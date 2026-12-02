"""Closed-loop software-in-the-loop test: both nodes in one executor, real ROS 2 topics."""
import os

import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor

from neurocruise_ros.controller_node import ACCControllerNode
from neurocruise_ros.sim_node import ACCSimNode


@pytest.mark.parametrize("scenario", ["hard_brake", "cut_in"])
def test_closed_loop_over_ros_topics(scenario):
    rclpy.init(args=["--ros-args", "-p", f"scenario:={scenario}", "-p", "rate_hz:=100.0",
                     "-p", "controller:=" + os.environ.get("NC_CONTROLLER", "mpc_cv")])
    try:
        sim, ctrl = ACCSimNode(), ACCControllerNode()
        ex = SingleThreadedExecutor()
        ex.add_node(sim)
        ex.add_node(ctrl)
        while not sim.done:
            ex.spin_once(timeout_sec=0.5)
        assert not sim.collided, f"collision in {scenario}"
        assert len(sim.u_log) > 0.8 * sim.sc.steps          # controller answered (almost) every frame
        assert min(sim.u_log) >= -3.0 - 1e-6 and max(sim.u_log) <= 2.0 + 1e-6
        sim.destroy_node(); ctrl.destroy_node()
    finally:
        rclpy.try_shutdown()
