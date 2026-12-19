#include <stdio.h>
#include <math.h>
#include <errno.h>
#include <stdlib.h>
#include "laplace.h"
#include "abkernel.h"

// Use Intel's MKL library for optimized BLAS and LAPACK
//#define USE_MKL 1
#undef USE_MKL
#define PACKED 1
//#undef PACKED

#ifdef USE_MKL
    #include <mkl.h>
    #include <mkl_lapacke.h>
#else
    //#include <lapacke.h>
    //#include <cblas.h>
    #include "sk_internal.h"
#endif

#ifdef PACKED
    /* for packing symmetric matrices into lower triangular */
    //#define IDX(_i, _j, _ld) ((_i) - 1 + (2*(_ld) - j) * (j - 1)/2)
    // this is for one based indexing
    //#define IDX(_i, _j, _ld) ((_i) - 1 + (_j)*((_j) - 1)/2)
    /* Upper triangular, 0-based index */
    #define IDX(_i, _j, _ld) ((_i) + (_j)*((_j) + 1)/2)
#else
    /* For matrix indexing */
    #define IDX(_i, _j, _ld) ((_i) + (_j)*(_ld))
#endif


//double *U, *V, *K, *A, *B, *sqrtW;

#define PVd(_v) \
Rprintf("[ "); \
for(i = 0; i < 8; ++i) \
    Rprintf("%d ", (_v)[i]); \
Rprintf("]\n");

#define PV(_v) \
Rprintf("[ "); \
for(i = 0; i < 8; ++i) \
    Rprintf("%0.4f ", (_v)[i]); \
Rprintf("]\n");

#define PM(A) \
for(i = 0; i < 6; ++i) { \
Rprintf("[ "); \
for (j = i; j < 6; ++j) { \
    Rprintf("%0.4f ", A[IDX(i,j,len)]); \
} \
Rprintf("]\n"); \
} \


//PRINT_MATRIX(A)
//for(i = 0; i < len; ++i) {
//printf("[ ");
//for (j = i; j < len; ++j) {
    //printf("%0.4f ", A[IDX(i,j,-1)]);
//}
//printf("]\n");
//}


/*
 * Compute the Laplace approximation on the CPU
 * All memory has to be allocated by the caller.
 */
/* Performance profile is roughly:
 *      10.1% - Computing K before the Newton-Raphson iterations
 *      89.8% - Newton-Raphson iterations
 *          80.0% - MKL-LAPACK routines for Cholesky factors and
 *                  matrix-vector products.
 *           8.8% - Computing A = I + sqrtW K sqrtW
 *           0.8% - Computing logp at the end of iteration
 *          <0.1% - Every other loop
 */
/*
 * UPDATE: 3/1/2022 - Using F77_CALL and R's internal BLAS/LAPACK
 * libraries rather than openblas. This will supposedly allow compilation
 * on most platforms.
 */
double
laplace_approx_core(
    int kernel, double a, double b, double c, double paramd,
    int *x, int *y, int *d, int len,
    double *U, double *V, double *B, double *sqrtW, double *K, double *A,
    int maxit, int *err)
{
    int i, j;
    int iter = 0;
    double k;
    double logp = -1.0, lastlogp = -INFINITY;
    double sqrt_eps = sqrt(2.2e-16);
    //lapack_int info, m, n, lda, ldb, nrhs;
    // not supported by R's R_ext/Lapack.h
    int info, m, n, lda, ldb, nrhs, oneint = 1, oneint2 = 1;
    double one = 1.0, zero = 0.0;
    double alpha = 1.0, beta = 0.0;
    double r;


    /* Initialization */
    for (i = 0; i < len; ++i)
        B[i] = 0;

    /* K does not change during iteration */
    /* approx ~10% of program spent here */
    for (i = 0; i < len; ++i) {
        K[IDX(i, i, len)] = exp(a) + exp(c);
        for (j = i + 1; j < len; ++j) {
            r = x[i] - x[j];
            if (kernel != AB_GAUSSIAN) {
                k = ab_cov(kernel, r, a, b, c, paramd);
            } else {
            r *= r;
            k = exp(a - r / (b*b))
                + exp(c - r / (paramd*paramd));
            }
            K[IDX(i, j, len)] = k;
#if !defined(PACKED)
            K[IDX(j, i, len)] = k;
#endif
        }
    }

    do {
        iter += 1;

        /* O(n): sqrtW <- sqrt(D * exp(B) / (1 + exp(B))^2) */
        /* compute and upload */
        for (i = 0; i < len; ++i)
            sqrtW[i] = sqrt(d[i] * exp(B[i])) / (1.0 + exp(B[i]));

        /* The CPU version of computing A, O(n^2) time */
        /* O(n^2): diag(n) + outer(sqrtW, sqrtW) * K */
        /* also approx. 10% of runtime */
        for (i = 0; i < len; ++i) {
            for (j = i; j < len; ++j) {
                k = sqrtW[i] * sqrtW[j] * K[IDX(i, j, len)];
                A[IDX(i, j, len)] = k;
#if !defined(PACKED)
                A[IDX(j, i, len)] = k;
#endif
            }
            A[IDX(i, i, len)] += 1.0;   /* Adding I */
        }
        
        /* O(n): W*B + (Y - D * exp(B) / (1 + exp(B))) */
        for (i = 0; i < len; ++i)
            V[i] = sqrtW[i]*sqrtW[i] * B[i] + y[i] - d[i] / (1.0 + exp(-B[i]));

        /* O(n^3): A <- t(chol(A)) */
        m = len;
        lda = m;
#ifdef PACKED
        //info = LAPACKE_dpptrf(LAPACK_COL_MAJOR, 'U', m, A);
        F77_CALL(dpptrf)("U", &m, A, &info FCONE);
#else
        //info = LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', m, A, lda);
        F77_CALL(dpotrf)("L", &m, A, &lda, &info FCONE);
#endif
        if (info != 0) {
            *err = LAPLACE_ERR_CHOL;
            err[1] = info;
            return NAN;
        }

        /* want to compute: A^{-1} sqrtW K V.
         * Set x = A^{-1} sqrtW K V, then it is clear that computing x
         * is equivalent to solving Ax = sqrtW K V, where A = LL^T was
         * the matrix just factorized.  Next code is to store sqrtW K V
         * into the scratch vector U.
         */
        /* U <- K V */
#ifdef PACKED
        //cblas_dspmv(CblasColMajor, CblasUpper, len, 1.0, K, V, 1, 0.0, U, 1);
        F77_CALL(dspmv)("U", &len, &alpha, K, V, &oneint, &beta, U, &oneint2 FCONE);
#else
        //cblas_dsymv(CblasColMajor, CblasLower, len, 1.0, K, len, V, 1, 0.0, U, 1);
        F77_CALL(dsymv)("L", &len, &alpha, K, len, V, &oneint, &beta, U, &oneint2 FCONE);
#endif

        /* U <- sqrtW U.  Note: sqrtW is a diagonal matrix */
        for (i = 0; i < len; ++i)
            U[i] = sqrtW[i] * U[i];

        /* Solve for x: Ax = U, gives x = LL^T sqrtW K V.  Store U <- x */
        n = len;
        nrhs = 1;
        lda = m;
#ifdef PACKED
        //info = LAPACKE_dpptrs(LAPACK_COL_MAJOR, 'U', n, nrhs, A, U, lda);
        F77_CALL(dpptrs)("U", &n, &nrhs, A, U, &lda, &info FCONE);
#else
        //info = LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'L', n, nrhs, A, lda, U, lda);
        F77_CALL(dpotrs)("L", &n, &nrhs, A, &lda, U, &lda, &info FCONE);
#endif
        if (info != 0) {
            *err = LAPLACE_ERR_SOLVE;
            return NAN;
        }

        /* U <- sqrtW U and V <- V - U */
        for (i = 0; i < len; ++i) {
            U[i] = sqrtW[i] * U[i];
            V[i] = V[i] - U[i];
        }

        /* Compute the new B, storing in U for now: B <- K V */
#ifdef PACKED
        //cblas_dspmv(CblasColMajor, CblasUpper, len, 1.0, K, V, 1, 0.0, B, 1);
        alpha = 1.0;
        beta = 0.0;
        one = 1.0;
        oneint = 1;
        F77_CALL(dspmv)("U", &len, &alpha, K, V, &oneint, &beta, B, &oneint2 FCONE);
#else
        //cblas_dsymv(CblasColMajor, CblasLower, len, 1.0, K, len, V, 1, 0.0, B, 1);
        alpha = 1.0;
        beta = 0.0;
        one = 1.0;
        oneint = 1;
        F77_CALL(dsymv)("L", &len, &alpha, K, len, V, &oneint, &beta, B, &oneint2 FCONE);
#endif
        
        /* Compute the approximate log likelihood for this iteration */
        lastlogp = logp;
        logp = 0;
        for (i = 0; i < len; ++i) {
            logp += -V[i]*B[i]/2.0 + (B[i]*y[i] - 
                d[i]*log(1.0 + exp(B[i]))) - log(A[IDX(i, i, len)]);
        }
        //printf("    iter %2d: logp=%0.10f\n", iter, logp);
    } while (fabs((logp - lastlogp) / logp) > sqrt_eps && iter < maxit);


    //printf("%d iterations\n", iter);
    if (iter > maxit) {
        *err = LAPLACE_ERR_MAXIT;
        return NAN;
    }

    *err = 0;
    return logp;
}


/* The error for a code from laplace_approx_core(). */
int
sk_laplace_fail(sk_err *e, const int *err, int maxit)
{
    if (err[0] == LAPLACE_ERR_CHOL)
        return sk_fail(e, SK_ERR_NUMERIC, "laplace_approx: CPU Cholesky factorization failed: %d", err[1]);
    if (err[0] == LAPLACE_ERR_SOLVE)
        return sk_fail(e, SK_ERR_NUMERIC, "laplace_approx: CPU Cholesky solve failed");
    if (err[0] == LAPLACE_ERR_MAXIT)
        return sk_fail(e, SK_ERR_NUMERIC, "laplace_approx: reached maxit=%d iterations without converging",
               maxit);
    return 0;
}


/*
 * Assume x, y and d have length len.  Instead of computing
 * the logp of the full (x,y,d), approximate by assuming each
 * chunk of size 'chunk' is independent.
 */
int
sk_laplace_approx_chunks(int chunk, const double *params, const int *cx, const int *cy,
    const int *cd, int len, double *U, double *V, double *B, double *sqrtW, double *K, double *A,
    int maxit, int verbose, int kernel, double *logp_out, sk_err *e)
{
    int i;
    int *xchunk, *ychunk, *dchunk;
    int thislen;
    double logp = 0, thislogp;
    double a = params[0], b = params[1], c = params[2], paramd = params[3];
    int *x = (int *) cx, *y = (int *) cy, *d = (int *) cd;

    if (verbose)
        Rprintf("chunk=%d, a=%f, b=%f, c=%f, d=%f, len=%d, maxit=%d, verbose=%d\n",
            chunk, a, b, c, paramd, len, maxit, verbose);

    for (i = 0; i*chunk < len; ++i) {
        xchunk = x + i*chunk;
        ychunk = y + i*chunk;
        dchunk = d + i*chunk;
        thislen = (chunk < len - i*chunk) ? chunk : len - i*chunk;
        int err[2] = {0, 0};
        thislogp = laplace_approx_core(kernel, a, b, c, paramd,
                xchunk, ychunk, dchunk, thislen,
                U, V, B, sqrtW, K, A,
                maxit, err);
        if (err[0] != 0)
            return sk_laplace_fail(e, err, maxit);
        logp += thislogp;
        if (verbose)
            Rprintf("chunk %d, N=%d, thislogp=%0.5f, logp=%0.5f\n",
                i, thislen, thislogp, logp);
    }
    *logp_out = logp;
    return 0;
}
