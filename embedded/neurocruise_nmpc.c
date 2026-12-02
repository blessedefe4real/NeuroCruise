/* NeuroCruise neural MPC - embedded C99 implementation (no malloc, no recursion). */
#include <math.h>
#include "neurocruise_nmpc.h"
#include "nc_weights.h"

nc_params_t nc_default_params(void) {
    nc_params_t p = {0.1f, 2.0f, 5.0f, -3.0f, 2.0f, 5.0f, 150.0f};
    return p;
}

static float clampf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }

static void features(const nc_params_t *p, float d, float v, float a, float u_prev,
                     const float h[NC_HIST_LEN], float f[NC_IN]) {
    const float v_lead = h[NC_HIST_LEN - 1];
    const float a_lead = (h[NC_HIST_LEN - 1] - h[NC_HIST_LEN - 6]) / (5.0f * p->ts);
    const float follow = (d < p->follow_range) ? 1.0f : 0.0f;
    const float d_c = fminf(d, p->follow_range);
    const float gap_err = (d_c - (p->d_min + p->t_gap * v)) * follow;
    const float thw = fminf(d_c / fmaxf(v, 1.0f), 6.0f);
    f[0] = d_c / 100.0f;            f[1] = v / 30.0f;
    f[2] = a / 3.0f;                f[3] = u_prev / 3.0f;
    f[4] = v_lead / 30.0f * follow; f[5] = (v_lead - v) / 10.0f * follow;
    f[6] = a_lead / 3.0f * follow;  f[7] = clampf(gap_err / 30.0f, -3.0f, 3.0f);
    f[8] = thw / 3.0f;              f[9] = follow;
    /* 10 history samples, every 3rd, oldest first, relative to the newest */
    for (int j = 0; j < 10; ++j) {
        const float hj = h[NC_HIST_LEN - 1 - 3 * (9 - j)];
        f[10 + j] = (hj - v_lead) / 5.0f * follow;
    }
}

float nc_step(const nc_params_t *p, float d, float v, float a, float u_prev,
              const float lead_hist[NC_HIST_LEN]) {
    float x[NC_IN], h0[NC_H0], h1[NC_H1];
    features(p, d, v, a, u_prev, lead_hist, x);
    for (int i = 0; i < NC_H0; ++i) {
        float s = NC_B0[i];
        const float *w = &NC_W0[i * NC_IN];
        for (int j = 0; j < NC_IN; ++j) s += w[j] * x[j];
        h0[i] = tanhf(s);
    }
    for (int i = 0; i < NC_H1; ++i) {
        float s = NC_B1[i];
        const float *w = &NC_W1[i * NC_H0];
        for (int j = 0; j < NC_H0; ++j) s += w[j] * h0[j];
        h1[i] = tanhf(s);
    }
    float s = NC_B2[0];
    for (int j = 0; j < NC_H1; ++j) s += NC_W2[j] * h1[j];
    const float act = tanhf(s);
    float u = (act >= 0.0f) ? p->u_max * act : -p->u_min * act;
    const float du = p->jerk_max * p->ts;
    u = clampf(u, u_prev - du, u_prev + du);
    return clampf(u, p->u_min, p->u_max);
}
