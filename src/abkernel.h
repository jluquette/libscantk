/*
 * Kernels of the allele balance (AB) model. The covariance of the latent AB f along a chromosome is
 *   K(r) = exp(a) k(r; b) + exp(c) k(r; d)
 * with one shape k for both components:
 *   AB_GAUSSIAN  k = exp(-r^2 / l^2)                         (SCAN2's original kernel)
 *   AB_MATERN12  k = exp(-s),                  s = |r| / l
 *   AB_MATERN32  k = (1 + s) exp(-s),          s = sqrt(3) |r| / l
 *   AB_MATERN52  k = (1 + s + s^2 / 3) exp(-s), s = sqrt(5) |r| / l
 * The codes are 2 nu for the Matern kernels. Only Matern kernels have a state-space (Kalman) form.
 */
#ifndef SCAN2_ABKERNEL_H
#define SCAN2_ABKERNEL_H

#include <math.h>

#define AB_GAUSSIAN 0
#define AB_MATERN12 1
#define AB_MATERN32 3
#define AB_MATERN52 5

#ifndef M_LN10
#define M_LN10 2.30258509299404568402
#endif

static inline int ab_kernel_valid(int kernel)
{
    return kernel == AB_GAUSSIAN || kernel == AB_MATERN12 || kernel == AB_MATERN32 || kernel == AB_MATERN52;
}

/* k(r; l) with unit amplitude; if dl is not NULL, *dl = dk / d log10(l). */
static inline double ab_kern(int kernel, double r, double l, double *dl)
{
    const double ar = fabs(r);
    double k, d;
    switch (kernel) {
    case AB_MATERN12: { const double s = ar / l, e = exp(-s); k = e; d = e * s; break; }
    case AB_MATERN32: { const double s = sqrt(3.0) * ar / l, e = exp(-s); k = (1 + s) * e; d = e * s * s; break; }
    case AB_MATERN52: { const double s = sqrt(5.0) * ar / l, e = exp(-s); k = (1 + s + s * s / 3) * e; d = e * s * s * (1 + s) / 3; break; }
    default: { const double q = r * r / (l * l), e = exp(-q); k = e; d = e * 2 * q; break; }
    }
    if (dl) *dl = d * M_LN10;
    return k;
}

/* The full covariance between positions r apart. For AB_GAUSSIAN this is computed exactly as SCAN2 always has
 * (exp(a - r^2/b^2) + exp(c - r^2/d^2)), so results with the Gaussian kernel do not change. */
static inline double ab_cov(int kernel, double r, double a, double b, double c, double d)
{
    if (kernel == AB_GAUSSIAN) {
        const double r2 = r * r;
        return exp(a - r2 / (b * b)) + exp(c - r2 / (d * d));
    }
    return exp(a) * ab_kern(kernel, r, b, NULL) + exp(c) * ab_kern(kernel, r, d, NULL);
}

#endif
