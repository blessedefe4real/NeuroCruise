"""ROS 2 node that simulates the ego vehicle and a lead vehicle (software-in-the-loop).

Publishes radar and ego-state topics at 10 Hz, applies /neurocruise/accel_cmd to
the NeuroCruise longitudinal plant, and logs a summary when the scenario ends.
Parameters: scenario (hard_brake | cut_in | stop_and_go | dissertation), real_time (bool).
"""
from __future__ import annotations

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray

from neurocruise import scenarios as S
from neurocruise.config import ACCParams, VehicleParams
from neurocruise.vehicle import EgoVehicle


class ACCSimNode(Node):
    def __init__(self):
        super().__init__("neurocruise_sim")
        self.declare_parameter("scenario", "hard_brake")
        self.declare_parameter("rate_hz", 10.0)
        self.sc = S.NAMED[self.get_parameter("scenario").value]()
        self.acc = ACCParams()
        self.ego = EgoVehicle(VehicleParams(), self.acc.ts, [self.sc.d0, self.sc.v0_ego, 0.0])
        self.k = 0
        self.u = 0.0
        self.rng = np.random.default_rng(0)
        self.min_gap = float("inf")
        self.u_log: list[float] = []
        self.done = False
        self.collided = False
        self.pub_radar = self.create_publisher(Float32MultiArray, "/neurocruise/radar", 10)
        self.pub_ego = self.create_publisher(Float32MultiArray, "/neurocruise/ego_state", 10)
        self.create_subscription(Float32, "/neurocruise/accel_cmd", self.on_cmd, 10)
        self.create_timer(1.0 / float(self.get_parameter("rate_hz").value), self.on_timer)

    def on_cmd(self, msg):
        self.u = float(msg.data)
        self.u_log.append(self.u)

    def on_timer(self):
        if self.done:
            return
        if self.k in self.sc.cut_ins:
            self.ego.x[0] = self.sc.cut_ins[self.k]
        d, v, a = self.ego.x
        self.min_gap = min(self.min_gap, d)
        if d <= 0:
            self.collided = True
        if d <= 0 or self.k >= self.sc.steps - 1:
            self.done = True
            self.get_logger().info(f"scenario '{self.sc.name}' finished: min gap {self.min_gap:.2f} m, "
                                   f"collision={self.collided}")
            return
        v_lead = self.sc.v_lead[self.k]
        self.pub_radar.publish(Float32MultiArray(data=[float(d), float(v_lead + self.rng.normal(0, 0.05))]))
        self.pub_ego.publish(Float32MultiArray(data=[float(v), float(a)]))
        self.ego.step(self.u, v_lead)
        self.k += 1


def main():
    rclpy.init()
    node = ACCSimNode()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
