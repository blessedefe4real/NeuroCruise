# neurocruise_ros

ROS 2 (Humble / Jazzy) wrapper for the NeuroCruise ACC controllers.

| Topic | Type | Direction |
|---|---|---|
| `/neurocruise/radar` | `std_msgs/Float32MultiArray` `[gap_m, lead_speed_mps]` | in |
| `/neurocruise/ego_state` | `std_msgs/Float32MultiArray` `[speed_mps, accel_mps2]` | in |
| `/neurocruise/accel_cmd` | `std_msgs/Float32` (m/s², saturated and rate-limited) | out |

```bash
pip install -e ../..            # the neurocruise Python package (from the repo root)
colcon build --packages-select neurocruise_ros && source install/setup.bash
ros2 launch neurocruise_ros acc_sil.launch.py controller:=mpc_gru scenario:=hard_brake
```

Controllers: `mpc_cv`, `mpc_gru`, `neural_mpc`, `pid`. The software-in-the-loop test
(`test/test_sil.py`) runs the controller and simulator nodes over real ROS 2 topics and is
executed in the official `ros:jazzy` container on every push (see `.github/workflows/ci.yml`).
