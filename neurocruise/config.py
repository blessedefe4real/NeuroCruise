"""Shared parameters.

Defaults mirror the original MSc dissertation (University of Salford, 2025):
m = 1500 kg, tau = 0.5 s, c_d = 0.3, c_f = 15, v_set = 30 m/s, t_gap = 2 s,
d_min = 5 m, Ts = 0.1 s, acceleration limits [-3, 2] m/s^2.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class VehicleParams:
    mass: float = 1500.0          # kg
    tau: float = 0.5              # s, powertrain / brake actuator lag
    c_d: float = 0.3              # aerodynamic drag coefficient (linearised)
    c_f: float = 15.0             # rolling resistance
    v_lin: float = 30.0           # m/s, linearisation speed for drag

    @property
    def k_drag(self) -> float:
        """Linearised drag gain, identical to the MATLAB model."""
        return (2.0 * self.c_d * self.v_lin + self.c_f) / self.mass


@dataclass(frozen=True)
class ACCParams:
    ts: float = 0.1               # s, sample time
    v_set: float = 30.0           # m/s, driver set speed
    t_gap: float = 2.0            # s, desired time headway
    d_min: float = 5.0            # m, standstill distance
    k_rel: float = 1.0            # s, closing-speed gain in the safe-distance law (eq. 3.26)
    dv_buffer: float = 2.0        # m/s, buffer in the dynamic set-speed law
    u_min: float = -3.0           # m/s^2
    u_max: float = 2.0            # m/s^2
    jerk_max: float = 5.0         # m/s^3, actuator rate limit
    follow_range: float = 150.0   # m, radar range: beyond this the ACC cruises
    t_gap_hard: float = 1.0       # s, soft-constraint headway the MPC must never undercut


@dataclass
class MPCWeights:
    q_gap: float = 0.6            # spacing error  (m^2)
    q_speed: float = 2.0          # speed error    (m/s)^2
    r_u: float = 0.5              # acceleration effort
    r_du: float = 25.0            # jerk / comfort
    rho_slack: float = 1e4        # safety-constraint violation penalty
    extra: dict = field(default_factory=dict)
