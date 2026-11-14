"""Spacing-aware Model Predictive Controller for ACC, solved with OSQP.

Compared with the original MATLAB design (OV weights [1 0], i.e. speed
tracking only) this formulation

* penalises the spacing error  d - (d_min + t_gap * v)   when following,
* tracks min(v_set, predicted v_lead) as speed reference,
* penalises jerk (du) for comfort and enforces a hard jerk limit,
* enforces a *soft* safety constraint  d_k >= d_min + t_gap_hard * v_k
  with an exact-penalty slack, so the QP is always feasible,
* plans against a pluggable lead-vehicle forecast (constant velocity,
  constant acceleration, learned GRU, or oracle).

Decision vector  z = [x_1..x_N (3N), u_0..u_{N-1} (N), s_1..s_N (N)].
"""
from __future__ import annotations

import time

import numpy as np
import osqp
from scipy import sparse

from ..config import ACCParams, MPCWeights, VehicleParams
from ..predictors.base import ConstantVelocity, LeadPredictor
from ..vehicle import discretize
from .base import Controller, Observation


class ACCMPC(Controller):
    def __init__(self, horizon: int = 60, predictor: LeadPredictor | None = None,
                 acc: ACCParams = ACCParams(), veh: VehicleParams = VehicleParams(),
                 weights: MPCWeights = MPCWeights(), name: str | None = None, robust: bool = False):
        self.N = horizon
        self.robust = robust   # tighten the safety constraint with the forecaster's lower quantile
        self.acc, self.veh, self.w = acc, veh, weights
        self.predictor = predictor or ConstantVelocity()
        self.name = name or f"MPC-{self.predictor.name.upper()}" + ("-Robust" if robust else "")
        self.A, self.B, self.E = discretize(veh, acc.ts)
        self.solve_times: list[float] = []
        self._build()

    # ------------------------------------------------------------------ setup
    def _idx(self):
        N = self.N
        xi = lambda k: 3 * (k - 1)          # k = 1..N
        ui = lambda k: 3 * N + k            # k = 0..N-1
        si = lambda k: 4 * N + (k - 1)      # k = 1..N
        return xi, ui, si

    def _cost_matrix(self, follow: bool):
        N, w, p = self.N, self.w, self.acc
        xi, ui, si = self._idx()
        nz = 5 * N
        P = np.zeros((nz, nz))
        c = np.array([1.0, -p.t_gap, 0.0])          # spacing error direction
        e = np.array([0.0, 1.0, 0.0])               # speed
        for k in range(1, N + 1):
            i = xi(k)
            blk = w.q_speed * np.outer(e, e)
            if follow:
                blk += w.q_gap * np.outer(c, c)
            P[i:i + 3, i:i + 3] += 2.0 * blk
            P[si(k), si(k)] += 2.0 * w.rho_slack
        for k in range(N):
            P[ui(k), ui(k)] += 2.0 * (w.r_u + w.r_du)
            if k > 0:
                P[ui(k - 1), ui(k - 1)] += 2.0 * w.r_du
                P[ui(k), ui(k - 1)] -= 2.0 * w.r_du
                P[ui(k - 1), ui(k)] -= 2.0 * w.r_du
        return sparse.triu(sparse.csc_matrix(P), format="csc")

    def _build(self):
        N, p = self.N, self.acc
        xi, ui, si = self._idx()
        nz = 5 * N
        rows = []
        # 1) dynamics: 3N equality rows
        Aeq = np.zeros((3 * N, nz))
        for k in range(1, N + 1):
            r = 3 * (k - 1)
            Aeq[r:r + 3, xi(k):xi(k) + 3] = np.eye(3)
            Aeq[r:r + 3, ui(k - 1)] = -self.B
            if k > 1:
                Aeq[r:r + 3, xi(k - 1):xi(k - 1) + 3] = -self.A
        rows.append(Aeq)
        # 2) input bounds, 3) rate bounds
        Au = np.zeros((N, nz)); Adu = np.zeros((N, nz))
        for k in range(N):
            Au[k, ui(k)] = 1.0
            Adu[k, ui(k)] = 1.0
            if k > 0:
                Adu[k, ui(k - 1)] = -1.0
        rows += [Au, Adu]
        # 4) soft safety headway, 5) soft v >= 0, 6) soft v <= v_set, 7) s >= 0
        As = np.zeros((N, nz)); Av0 = np.zeros((N, nz)); Avs = np.zeros((N, nz)); Asl = np.zeros((N, nz))
        for k in range(1, N + 1):
            i, j = xi(k), si(k)
            As[k - 1, i] = 1.0; As[k - 1, i + 1] = -p.t_gap_hard; As[k - 1, j] = 1.0
            Av0[k - 1, i + 1] = 1.0; Av0[k - 1, j] = 1.0
            Avs[k - 1, i + 1] = 1.0; Avs[k - 1, j] = -1.0
            Asl[k - 1, j] = 1.0
        rows += [As, Av0, Avs, Asl]
        self.Acon = sparse.csc_matrix(np.vstack(rows))
        self._r_dyn = slice(0, 3 * N)
        self._r_du = slice(4 * N, 5 * N)
        self._r_safe = slice(5 * N, 6 * N)
        inf = 1e9
        du = p.jerk_max * p.ts
        self.l0 = np.concatenate([np.zeros(3 * N), np.full(N, p.u_min), np.full(N, -du),
                                  np.full(N, p.d_min), np.zeros(N), np.full(N, -inf), np.zeros(N)])
        self.u0 = np.concatenate([np.zeros(3 * N), np.full(N, p.u_max), np.full(N, du),
                                  np.full(N, inf), np.full(N, inf), np.full(N, p.v_set), np.full(N, inf)])
        self.solvers = {}
        for follow in (True, False):
            s = osqp.OSQP()
            s.setup(P=self._cost_matrix(follow), q=np.zeros(nz), A=self.Acon,
                    l=self.l0.copy(), u=self.u0.copy(), verbose=False, warm_starting=True,
                    polishing=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=10000)
            self.solvers[follow] = s

    # -------------------------------------------------------------- runtime
    def reset(self):
        self.solve_times = []
        self.predictor.reset()
        self.last_plan = None

    def act(self, obs: Observation) -> float:
        N, p, w = self.N, self.acc, self.w
        xi, ui, si = self._idx()
        follow = obs.d < p.follow_range
        v_lead_pred = self.predictor.predict(obs.lead_history, N, p.ts, obs.future_truth)
        x0 = np.array([obs.d, obs.v, obs.a])

        # equality RHS: E w_k (+ A x0 for the first block)
        beq = np.outer(v_lead_pred, self.E).ravel()
        beq[0:3] += self.A @ x0
        lo, hi = self.l0.copy(), self.u0.copy()
        lo[self._r_dyn] = beq; hi[self._r_dyn] = beq
        du = p.jerk_max * p.ts
        lower = getattr(self.predictor, "last_lower", None)
        if self.robust and lower is not None:
            # gap is linear in v_lead: pessimistic gap = nominal - ts * cumsum(v_med - v_low)
            # (d_k depends on w_0..w_{k-1}, each entering through E = [ts, 0, 0])
            shortfall = p.ts * np.cumsum(np.maximum(v_lead_pred - lower, 0.0))[:N]
            lo[self._r_safe] = p.d_min + shortfall
        lo[self._r_du.start] = obs.u_prev - du
        hi[self._r_du.start] = obs.u_prev + du

        # linear cost
        q = np.zeros(5 * N)
        vref = np.minimum(p.v_set, v_lead_pred) if follow else np.full(N, p.v_set)
        for k in range(1, N + 1):
            i = xi(k)
            q[i + 1] += -2.0 * w.q_speed * vref[k - 1]
            if follow:
                q[i] += -2.0 * w.q_gap * p.d_min
                q[i + 1] += 2.0 * w.q_gap * p.t_gap * p.d_min
            q[si(k)] += w.rho_slack
        q[ui(0)] += -2.0 * w.r_du * obs.u_prev

        solver = self.solvers[follow]
        solver.update(q=q, l=lo, u=hi)
        t0 = time.perf_counter()
        res = solver.solve(raise_error=False)
        self.solve_times.append((time.perf_counter() - t0) * 1e3)
        status = getattr(res.info, "status_val", None)
        self.last_status = status
        ok = res.x is not None and np.all(np.isfinite(res.x))
        if ok:
            self.last_plan = res.x
            self.last_prediction = v_lead_pred
            u_cmd = res.x[ui(0)]
        else:   # safe fallback: brake if inside the safe headway, else hold
            u_cmd = p.u_min if obs.d < p.d_min + p.t_gap * obs.v else obs.u_prev
        # actuator envelope is always respected, even on an inexact solve
        u_cmd = np.clip(u_cmd, obs.u_prev - du, obs.u_prev + du)
        return float(np.clip(u_cmd, p.u_min, p.u_max))
