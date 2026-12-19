/*
 * libscantk: the numerical core shared by scantk and the r-scan2 R package.
 *
 * Plain C, no R and no htslib. Threads are pthreads; the functions that take
 * `nthreads` give the same results for any number of threads. BLAS and LAPACK
 * are called through their Fortran interfaces (dpotrf_ and friends): inside R
 * they resolve to R's own BLAS and LAPACK, so results match R bit for bit;
 * a standalone program links the system's.
 *
 * Errors: every function returns 0 on success, or a nonzero code with a
 * message in *err (the text r-scan2 has always raised). Outputs are written
 * into buffers the caller allocates; their sizes are given with each function.
 *
 * Matrices are column-major (as R stores them): element (i, j) of an n-row
 * matrix is m[i + j * n].
 */
#ifndef SCANTK_SCANTK_H
#define SCANTK_SCANTK_H

#ifdef __cplusplus
extern "C" {
#endif

#define SK_ERRLEN 256

typedef struct {
    int code;              /* 0: no error */
    char msg[SK_ERRLEN];
} sk_err;

/* Messages written by verbose code paths go to this function (default:
 * stdout). r-scan2 sets it to R's Rprintf. */
typedef void (*sk_print_fn)(const char *msg);
void sk_set_print(sk_print_fn fn);

/* R's NA for doubles: a NaN with a particular payload. Functions documented
 * to return NA write this value, so R sees NA rather than NaN. */
double sk_na_real(void);

/* ---------------------------------------------------------------------------
 * Allele balance (AB) model
 *
 * Kernel codes: 0 Gaussian (SCAN2's original), 1, 3, 5 Matern nu = 1/2, 3/2,
 * 5/2. Likelihood codes: SK_AB_TILES (dense Laplace in independent blocks,
 * any kernel) or SK_AB_KALMAN (whole blocks by Kalman passes, Matern only).
 * Training data: n hSNPs, position x, hap1 count y, depth d; seg[i] != 0
 * where an independent block starts (seg[0] must be nonzero); positions
 * sorted within each block.
 */
#define SK_AB_TILES  0
#define SK_AB_KALMAN 1

#define SK_AB_GAUSSIAN 0
#define SK_AB_MATERN12 1
#define SK_AB_MATERN32 3
#define SK_AB_MATERN52 5

int sk_ab_kernel_valid(int kernel);

/* log q (Newton from f = 0) for each of np parameter rows (params: np x 4,
 * a, b, c, d with b, d in bp). logq: np values. */
int sk_ab_logq(const double *x, const double *y, const double *d, const int *seg, int n,
    int likelihood, int kernel, const double *params, int np, int nthreads,
    double *logq, sk_err *err);

/* Scores each of ns screen rows (screen: ns x 4, theta = a, log10 b, c,
 * log10 d) with the cold objective, runs projected BFGS from the nbest best
 * (ties: first row) and writes:
 *   screen_logq  ns values
 *   starts       nbest x 6: start row (1-based), a, b, c, d (bp, b <= d), logq
 *   nev          total objective evaluations
 * nbest must be in 1..ns. */
int sk_ab_fit_gradient(const double *x, const double *y, const double *d, const int *seg, int n,
    int likelihood, int kernel, const double *screen, int ns, int nbest, int nthreads, int maxit,
    double *screen_logq, double *starts, double *nev, sk_err *err);

/* Kalman posterior of the AB at every row (one block: seg is ignored past
 * seg[0]). params: a, b, c, d (bp). Rows with d = 0 carry no observation; at
 * rows with loo[i] != 0 that have reads, the row's own observation is left
 * out. out: n x 2 (mean, sd). */
int sk_ab_kalman_predict(const double *x, const double *y, const double *d, const int *seg, int n,
    int kernel, const double *params, const int *loo, double *out, sk_err *err);

/* Laplace approximation errors (laplace_approx_core()); the message for each
 * is made by sk_laplace_message(). */
#define SK_LAPLACE_ERR_CHOL  1
#define SK_LAPLACE_ERR_SOLVE 2
#define SK_LAPLACE_ERR_MAXIT 3

/* The approximate log likelihood of the tiled (SCAN2) model, summed over
 * consecutive blocks of `chunk` SNPs, for each of np parameter rows (params:
 * np x 4, a, b, c, d). x, y, d: len integers. logp: np values. */
int sk_abmodel_logp_many(int chunk, const double *params, int np, const int *x, const int *y,
    const int *d, int len, int maxit, int nthreads, int kernel, double *logp, sk_err *err);

/* One Laplace approximation over len SNPs with caller buffers (SCAN2's
 * laplace_approx_chunk_cpu(): the buffers keep the last block's state).
 * U, V, B, sqrtW: chunk values; K, A: chunk x chunk. *logp: the sum over
 * blocks. Verbose output goes through sk_set_print(). */
int sk_laplace_approx_chunks(int chunk, const double *params, const int *x, const int *y,
    const int *d, int len, double *U, double *V, double *B, double *sqrtW, double *K, double *A,
    int maxit, int verbose, int kernel, double *logp, sk_err *err);

/* AB estimates at nsites positions (spos) from the hSNPs (hpos, hap1, hap2:
 * nh values) within `flank` bp, at most maxh on each side, with SCAN2's dense
 * Laplace model (params: a, b, c, d). out: nsites x 2 (gp.mu, gp.sd). */
int sk_infer_gp_sites(const double *spos, int nsites, const int *hpos, const int *hap1,
    const int *hap2, int nh, const double *params, double flank, int maxh, int maxit,
    int nthreads, int kernel, double *out, sk_err *err);

/* ---------------------------------------------------------------------------
 * Mutation models (SCAN2's abc, lysis and MDA models)
 */

/* A binomial density with R's dbinom() signature (give_log nonzero: log).
 * r-scan2 passes R's own; it must be thread-safe. */
typedef double (*sk_dbinom_fn)(double x, double n, double p, int give_log);

/* For each of n sites with todo[i] != 0: abc.pv, lysis.pv, lysis.beta,
 * mda.pv, mda.beta into out (n x 5; other rows untouched), by Gauss-Hermite
 * quadrature with nodes ghx and weights ghw (nq each). redo[i] is set to 1
 * where a result or table value is not finite (r-scan2 recomputes those
 * sites in R), else 0. */
int sk_mut_model_pvs(const double *alt, const double *dp, const double *mu, const double *sd,
    const int *todo, int n, const double *ghx, const double *ghw, int nq, int nthreads,
    sk_dbinom_fn dbinom, double *out, int *redo, sk_err *err);

/* ---------------------------------------------------------------------------
 * Excess CIGAR scores
 *
 * For each of n sites with scores (x, y): mean(xt >= x & yt >= y, na.rm=TRUE)
 * over the m null sites, with R's three-valued logic (see cigar_scores.c).
 * Unless legacy, sites with dp or bulkdp 0 score 0 and sites with dp or
 * bulkdp NA score NA. out: n values.
 */
int sk_cigar_emp_scores(const double *xt, const double *yt, long m, const double *x,
    const double *y, const double *dp, const double *bulkdp, long n, int legacy,
    double *out, sk_err *err);

#ifdef __cplusplus
}
#endif

#endif
