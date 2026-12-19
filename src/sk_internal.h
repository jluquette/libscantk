/*
 * Internal to libscantk: what the numerical code took from R's headers, in
 * plain C. The code moved from r-scan2 keeps R's spellings (ISNAN, R_FINITE,
 * F77_CALL, Rprintf) so its arithmetic lines are unchanged; they mean the same
 * here as in R.
 */
#ifndef SCANTK_SK_INTERNAL_H
#define SCANTK_SK_INTERNAL_H

#include <math.h>
#include <stddef.h>
#include "scantk/scantk.h"

/* R_ext/Arith.h */
#define ISNAN(x)    (isnan(x) != 0)
#define R_FINITE(x) (isfinite(x) != 0)
#define R_PosInf    INFINITY
#define R_NegInf    (-INFINITY)
#define NA_REAL     sk_na_real()

/* R_ext/RS.h: Fortran names carry a trailing underscore; character
 * arguments have hidden lengths (USE_FC_LEN_T), passed by FCONE. */
#define F77_CALL(x) x ## _
#define FC_LEN_T    size_t
#define FCONE       , (FC_LEN_T) 1

/* R_ext/Print.h */
void sk_printf(const char *fmt, ...);
#define Rprintf sk_printf

/* errors */
int sk_fail(sk_err *err, int code, const char *fmt, ...);
#define SK_ERR_INPUT 1
#define SK_ERR_ALLOC 2
#define SK_ERR_NUMERIC 3

/* BLAS and LAPACK, as R_ext/BLAS.h and R_ext/Lapack.h declare them */
void dpotrf_(const char *uplo, const int *n, double *a, const int *lda, int *info, FC_LEN_T);
void dpotri_(const char *uplo, const int *n, double *a, const int *lda, int *info, FC_LEN_T);
void dpotrs_(const char *uplo, const int *n, const int *nrhs, const double *a, const int *lda,
    double *b, const int *ldb, int *info, FC_LEN_T);
void dpptrf_(const char *uplo, const int *n, double *ap, int *info, FC_LEN_T);
void dpptrs_(const char *uplo, const int *n, const int *nrhs, const double *ap, double *b,
    const int *ldb, int *info, FC_LEN_T);
void dsymv_(const char *uplo, const int *n, const double *alpha, const double *a, const int *lda,
    const double *x, const int *incx, const double *beta, double *y, const int *incy, FC_LEN_T);
void dspmv_(const char *uplo, const int *n, const double *alpha, const double *ap,
    const double *x, const int *incx, const double *beta, double *y, const int *incy, FC_LEN_T);
void dgemv_(const char *trans, const int *m, const int *n, const double *alpha, const double *a,
    const int *lda, const double *x, const int *incx, const double *beta, double *y,
    const int *incy, FC_LEN_T);
void dtrsm_(const char *side, const char *uplo, const char *transa, const char *diag,
    const int *m, const int *n, const double *alpha, const double *a, const int *lda,
    double *b, const int *ldb, FC_LEN_T, FC_LEN_T, FC_LEN_T, FC_LEN_T);

#endif
