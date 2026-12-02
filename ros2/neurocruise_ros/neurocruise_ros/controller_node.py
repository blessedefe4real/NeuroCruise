"""ROS 2 node that runs a NeuroCruise ACC controller.

Subscribes
  /neurocruise/radar      std_msgs/Float32MultiArray  [gap_m, lead_speed_mps]
  /neurocruise/ego_state  std_msgs/Float32MultiArray  [speed_mps, accel_mps2]
Publishes
  /neurocruise/accel_cmd  std_msgs/Float32            commanded acceleration [m/s^2]
Parameters
  controller   one of: mpc_gru, mpc_cv, neural_mpc, pid      (default mpc_cv)
  models_dir   folder with the trained models                (default <repo>/models)
  rate_hz      control rate                                   (default 10.0)
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray

from neurocruise.config import ACCParams
from neurocruise.controllers import ACCMPC, Observation, PIDACC
from neurocruise.predictors import ConstantVelocity

HIST = 30


def build_controller(kind: str, models_dir: Path):
    if kind == "pid":
        return PIDACC()
    if kind == "mpc_cv":
        return ACCMPC(predictor=ConstantVelocity())
    if kind == "mpc_gru":
        from neurocruise.predictors.gru import GRUPredictor
        return ACCMPC(predictor=GRUPredictor.load(models_dir / "lead_gru.pt"))
    if kind == "neural_mpc":
        from neurocruise.imitation import NeuralMPC, NumpyMLP
        return NeuralMPC(NumpyMLP.load(models_dir / "neural_mpc.npz"), fallback=ACCMPC())
    raise ValueError(f"unknown controller '{kind}'")


class ACCControllerNode(Node):
    def __init__(self):
        super().__init__("neurocruise_acc")
        default_models = str(Path(__file__).resolve().parents[3] / "models")
        self.declare_parameter("controller", "mpc_cv")
        self.declare_parameter("models_dir", default_models)
        self.declare_parameter("rate_hz", 10.0)
        kind = self.get_parameter("controller").value
        models_dir = self.get_parameter("models_dir").value or default_models
        self.ctrl = build_controller(kind, Path(models_dir))
        self.ctrl.reset()
        self.acc = ACCParams()
        self.radar = None
        self.ego = None
        self.hist: list[float] = []
        self.u_prev = 0.0
        self.k = 0
        self.pub = self.create_publisher(Float32, "/neurocruise/accel_cmd", 10)
        self.create_subscription(Float32MultiArray, "/neurocruise/radar", self.on_radar, 10)
        self.create_subscription(Float32MultiArray, "/neurocruise/ego_state", self.on_ego, 10)
        self.create_timer(1.0 / float(self.get_parameter("rate_hz").value), self.on_timer)
        self.get_logger().info(f"NeuroCruise ACC running controller '{kind}' ({self.ctrl.name})")

    def on_radar(self, msg):
        self.radar = (float(msg.data[0]), float(msg.data[1]))

    def on_ego(self, msg):
        self.ego = (float(msg.data[0]), float(msg.data[1]))

    def on_timer(self):
        if self.radar is None or self.ego is None:
            return
        gap, v_lead = self.radar
        v, a = self.ego
        if not self.hist:
            self.hist = [v_lead] * HIST
        self.hist = (self.hist + [v_lead])[-HIST:]
        t0 = time.perf_counter()
        u = self.ctrl.act(Observation(self.k, gap, v, a, np.asarray(self.hist), self.u_prev))
        dt_ms = (time.perf_counter() - t0) * 1e3
        if dt_ms > 1e3 / 10.0:
            self.get_logger().warn(f"control step took {dt_ms:.1f} ms (deadline overrun)")
        self.u_prev = u
        self.k += 1
        self.pub.publish(Float32(data=float(u)))


def main():
    rclpy.init()
    node = ACCControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
