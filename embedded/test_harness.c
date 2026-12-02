#define _POSIX_C_SOURCE 199309L
/* Reads test vectors (d v a u_prev hist[30]) from stdin, prints nc_step outputs,
 * then times the controller. Build: gcc -O2 -std=c99 test_harness.c neurocruise_nmpc.c -lm */
#include <stdio.h>
#include <time.h>
#include "neurocruise_nmpc.h"

int main(void) {
    nc_params_t p = nc_default_params();
    float d, v, a, up, h[NC_HIST_LEN];
    int n = 0;
    while (scanf("%f %f %f %f", &d, &v, &a, &up) == 4) {
        for (int i = 0; i < NC_HIST_LEN; ++i)
            if (scanf("%f", &h[i]) != 1) return 1;
        printf("%.7f\n", nc_step(&p, d, v, a, up, h));
        ++n;
    }
    /* timing */
    volatile float sink = 0.0f;
    const int iters = 200000;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; ++i) sink += nc_step(&p, d + 1e-6f * (float)(i & 7), v, a, up, h);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ns = ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / iters;
    fprintf(stderr, "TIMING_NS %.1f\n", ns);
    return 0;
}
