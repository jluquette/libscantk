/* The Laplace approximation of the allele balance model (laplace.c), shared
 * with the threaded per-site estimation in infer_gp.c. */
#ifndef SCAN2_LAPLACE_H
#define SCAN2_LAPLACE_H

#include "sk_internal.h"

#define LAPLACE_ERR_CHOL  1
#define LAPLACE_ERR_SOLVE 2
#define LAPLACE_ERR_MAXIT 3

/* kernel: an AB_* code of abkernel.h (AB_GAUSSIAN gives SCAN2's original arithmetic). Thread-safe: touches no R object. Returns logp, or NAN with err[0] set
 * to one of the codes above (err[1] holds the LAPACK info for CHOL). On
 * return B holds the mode of the approximation. */
double laplace_approx_core(int kernel, double a, double b, double c, double paramd,
    int *x, int *y, int *d, int len,
    double *U, double *V, double *B, double *sqrtW, double *K, double *A,
    int maxit, int *err);

/* Sets *e to the error for err (the message r-scan2 has always raised) and
 * returns its code. */
int sk_laplace_fail(sk_err *e, const int *err, int maxit);

#endif
