/* NeuroCruise neural MPC - embedded C99 implementation. */
#ifndef NEUROCRUISE_NMPC_H
#define NEUROCRUISE_NMPC_H

#define NC_HIST_LEN 30     /* lead-speed history samples (10 Hz) */

typedef struct {
    float ts;              /* sample time [s]                 (0.1) */
    float t_gap;           /* desired time gap [s]            (2.0) */
    float d_min;           /* standstill distance [m]         (5.0) */
    float u_min, u_max;    /* acceleration limits [m/s^2]     (-3.0, 2.0) */
    float jerk_max;        /* actuator rate limit [m/s^3]     (5.0) */
    float follow_range;    /* radar range [m]                 (150.0) */
} nc_params_t;

/* Default parameters identical to the Python ACCParams(). */
nc_params_t nc_default_params(void);

/* One control step. lead_hist: measured lead speeds [m/s], oldest first, newest last.
 * Returns the commanded acceleration [m/s^2], already saturated and rate-limited. */
float nc_step(const nc_params_t *p, float d, float v, float a, float u_prev,
              const float lead_hist[NC_HIST_LEN]);

#endif
