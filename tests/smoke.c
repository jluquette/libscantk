/* Standalone smoke test: the library links and runs without R. */
#include <math.h>
#include <stdio.h>
#include "scantk/scantk.h"

int main(void)
{
    sk_err e = {0};
    double x[6] = {100, 900, 2000, 3500, 5200, 8000}, y[6] = {5, 7, 2, 9, 4, 6}, d[6] = {10, 12, 9, 15, 8, 11};
    int seg[6] = {1, 0, 0, 0, 0, 0};
    double params[4] = {-2, 1e3, -3, 1e4}, logq[1], pred[12];
    int loo[6] = {0};
    if (sk_ab_logq(x, y, d, seg, 6, SK_AB_KALMAN, SK_AB_MATERN52, params, 1, 2, logq, &e)) { printf("error: %s\n", e.msg); return 1; }
    if (sk_ab_kalman_predict(x, y, d, seg, 6, SK_AB_MATERN52, params, loo, pred, &e)) { printf("error: %s\n", e.msg); return 1; }
    printf("logq %.6f  mean[0] %.6f sd[0] %.6f\n", logq[0], pred[0], pred[6]);
    double xt[4] = {1, 2, 3, 4}, yt[4] = {4, 3, 2, 1}, sx[2] = {2, 5}, sy[2] = {2, 0}, dp[2] = {5, 5}, out[2];
    if (sk_cigar_emp_scores(xt, yt, 4, sx, sy, dp, dp, 2, 0, out, &e)) { printf("error: %s\n", e.msg); return 1; }
    printf("cigar %.3f %.3f\n", out[0], out[1]);
    int rc = sk_ab_logq(x, y, d, seg, 6, SK_AB_KALMAN, SK_AB_GAUSSIAN, params, 1, 1, logq, &e);
    printf("expected error %d: %s\n", rc, e.msg);
    return !(isfinite(logq[0]) && rc != 0);
}
