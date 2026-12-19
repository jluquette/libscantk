/*
 * Allele balance estimation at many sites, threaded: the per-site loop of
 * infer_gp1() (R/fitting.R) in C. For each site it selects the window of
 * training SNPs exactly as infer_gp_block() does (leaving out training SNPs
 * at the site itself), fits the Laplace approximation with
 * laplace_approx_core() and predicts the mean and variance at the site as
 * alg3_2_2() does.
 *
 * Results must be bit-identical to the R code, so every step repeats R's
 * arithmetic in R's order and makes the same BLAS and LAPACK calls R makes
 * (chol -> dpotrf, forwardsolve -> dtrsm, %*% -> dgemv, or R's long double
 * loop when an operand is not finite). Sites are independent, so the number
 * of threads does not change any result. Thread workers touch no R object.
 *
 * BLAS must run single-threaded (e.g. OPENBLAS_NUM_THREADS=1) both for
 * reproducibility and to avoid oversubscribing cores. With an OpenMP build of
 * the BLAS (e.g. libopenblasp), that is not enough: OpenMP's thread limit is
 * per thread, and threads created here start at the default (every core), so
 * each worker's dpotrf would run its own team. Each worker therefore sets its
 * own OpenMP limit to 1, through omp_set_num_threads() looked up at run time,
 * so that scan2 need not be built with OpenMP.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE   /* RTLD_DEFAULT on Linux */
#endif
#include <math.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include "laplace.h"
#include "abkernel.h"

/* R evaluates a*b + c as two roundings; never fuse them into an FMA.
 * Clang obeys the pragmas below. GCC ignores them and, by default, fuses
 * wherever the target has FMA instructions (e.g. Ubuntu's x86-64-v3
 * builds), so for GCC contraction is turned off with its optimize pragma. */
#pragma STDC FP_CONTRACT OFF
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif


#define GP_ERR_POTRF     101   /* chol(): leading minor not positive */
#define GP_ERR_SINGULAR  102   /* backsolve(): zero on the diagonal */
#define GP_ERR_NA        103   /* "NA values predicted" */
#define GP_ERR_ALLOC     104

typedef struct {
    /* inputs */
    const double *spos; int nsites;   /* may be non-integer (window midpoints) */
    const int *hpos, *hap1, *hap2; int nh;
    double a, b, c, d;
    int kernel;
    double flank; int maxh, maxit;
    /* outputs */
    double *mu, *sd;
    /* scheduling and errors */
    int next;
    pthread_mutex_t lock;
    int err[2], err_site;
} gp_job;

typedef struct {
    int cap;
    int *x, *y, *dd, *rows;
    double *U, *V, *B, *sqrtW, *Kp, *Ap;   /* laplace_approx_core buffers */
    double *K, *M, *L, *covK, *vec, *v;   /* prediction */
} gp_work;

/* Number of elements of the sorted v[0..n) that are <= q (findInterval). */
static int count_le(const int *v, int n, double q)
{
    int lo = 0, hi = n;
    while (lo < hi) {
        int m = lo + (hi - lo) / 2;
        if ((double) v[m] <= q) lo = m + 1; else hi = m;
    }
    return lo;
}

/* Number of elements < q. */
static int count_lt(const int *v, int n, double q)
{
    int lo = 0, hi = n;
    while (lo < hi) {
        int m = lo + (hi - lo) / 2;
        if ((double) v[m] < q) lo = m + 1; else hi = m;
    }
    return lo;
}

/* R's mayHaveNaNOrInf(), exactly: any non-finite value. */
static int not_finite(const double *x, int n)
{
    for (int i = 0; i < n; i++)
        if (!R_FINITE(x[i])) return 1;
    return 0;
}

/* R's %*% of a 1 x n matrix x and an n-vector y (matprod, R_Matprod
 * "default"): dgemv, or the long double loop if an operand is not finite. */
static double matprod_1xn(const double *x, const double *y, int n)
{
    double z = 0;
    if (not_finite(x, n) || not_finite(y, n)) {
        long double sum = 0.0;   /* R's LDOUBLE */
        for (int j = 0; j < n; j++)
            sum += x[j] * y[j];
        return (double) sum;
    }
    int one_i = 1, nrx = 1;
    double one = 1.0, zero = 0.0;
    F77_CALL(dgemv)("N", &nrx, &n, &one, x, &nrx, y, &one_i, &zero, &z, &one_i FCONE);
    return z;
}

/* K_func() in R: exp(a - (x - y)^2 / b^2) + exp(c - (x-y)^2 / d^2). For
 * whole-number positions, subtracting as doubles is exact, so it equals R's
 * integer subtraction; for a non-integer site R subtracts as doubles too. */
static inline double kfun(int kernel, double x, double y, double a, double b, double c, double d)
{
    if (kernel != AB_GAUSSIAN) return ab_cov(kernel, x - y, a, b, c, d);
    double diff = x - y;
    double r = diff * diff;
    return exp(a - r / (b * b)) + exp(c - r / (d * d));
}

static inline double safer_s(double x)
{
    return x <= 0 ? exp(x) / (1 + exp(x)) : 1 / (1 + exp(-x));
}

static int work_alloc(gp_work *w, int cap)
{
    memset(w, 0, sizeof(*w));
    w->cap = cap;
    size_t n = cap, n2 = (size_t) cap * cap;
    w->x = malloc(n * sizeof(int)); w->y = malloc(n * sizeof(int));
    w->dd = malloc(n * sizeof(int)); w->rows = malloc(n * sizeof(int));
    w->U = calloc(n, sizeof(double)); w->V = calloc(n, sizeof(double));
    w->B = calloc(n, sizeof(double)); w->sqrtW = calloc(n, sizeof(double));
    w->Kp = calloc(n2, sizeof(double)); w->Ap = calloc(n2, sizeof(double));
    w->K = malloc(n2 * sizeof(double)); w->M = malloc(n2 * sizeof(double));
    w->L = malloc(n2 * sizeof(double)); w->covK = malloc(n * sizeof(double));
    w->vec = malloc(n * sizeof(double)); w->v = malloc(n * sizeof(double));
    return w->x && w->y && w->dd && w->rows && w->U && w->V && w->B && w->sqrtW &&
        w->Kp && w->Ap && w->K && w->M && w->L && w->covK && w->vec && w->v;
}

static void work_free(gp_work *w)
{
    void *p[] = { w->x, w->y, w->dd, w->rows, w->U, w->V, w->B, w->sqrtW,
        w->Kp, w->Ap, w->K, w->M, w->L, w->covK, w->vec, w->v };
    for (size_t i = 0; i < sizeof(p) / sizeof(p[0]); i++) free(p[i]);
}

/* One site: infer_gp_block() for ssnvs = the site and hsnps = the training
 * SNPs minus those at the site's position. Returns 0 or an error code. */
static int one_site(const gp_job *j, gp_work *w, int s, int *err)
{
    double p = j->spos[s];
    /* training SNPs at the site's position are left out (infer_gp1's
     * hsnps[-hsnp.map[i],]); being sorted, they are a contiguous block */
    int r0 = count_lt(j->hpos, j->nh, p);
    int nrem = count_le(j->hpos, j->nh, p) - r0;
    int nh = j->nh - nrem;
    if (nh <= 0) return GP_ERR_NA;

    /* findInterval() on the reduced table */
#define FI(q) (count_le(j->hpos, j->nh, (q)) - ((p) <= (q) ? nrem : 0))
    int right = FI(p);
    int down = FI(p + j->flank);
    if (right + j->maxh < down) down = right + j->maxh;
    int left = FI(p);
    int up = FI(p - j->flank);
    if (left - j->maxh > up) up = left - j->maxh;
#undef FI

    /* rows max(up, 1):min(down, nh) of the reduced table, 1-based; R's ':'
     * counts down when from > to and index 0 selects nothing */
    int from = up > 1 ? up : 1, to = down < nh ? down : nh;
    int n = 0, step = from <= to ? 1 : -1;
    for (int r = from; ; r += step) {
        if (r >= 1) {
            if (n >= w->cap) return GP_ERR_ALLOC;
            int k = r - 1;                    /* 0-based, reduced table */
            w->rows[n++] = k < r0 ? k : k + nrem;
        }
        if (r == to) break;
    }
    for (int i = 0; i < n; i++) {
        int k = w->rows[i];
        w->x[i] = j->hpos[k];
        w->y[i] = j->hap1[k];
        w->dd[i] = j->hap1[k] + j->hap2[k];
    }

    /* abmodel_approx_logp() with hsnp.chunksize >= n: one block */
    laplace_approx_core(j->kernel, j->a, j->b, j->c, j->d, w->x, w->y, w->dd, n,
        w->U, w->V, w->B, w->sqrtW, w->Kp, w->Ap, j->maxit, err);
    if (err[0] != 0) return err[0];
    const double *mode = w->B;

    /* alg3_2_2(): K and covK by outer(..., K_func) */
    double site = j->spos[s];
    for (int jj = 0; jj < n; jj++)
        for (int i = 0; i < n; i++)
            w->K[i + (size_t) jj * n] = kfun(j->kernel, w->x[i], w->x[jj], j->a, j->b, j->c, j->d);
    for (int i = 0; i < n; i++)
        w->covK[i] = kfun(j->kernel, w->x[i], site, j->a, j->b, j->c, j->d);

    /* mean.new <- t(covK) %*% (ctx$y - ctx$d * safer_s(mode)) */
    for (int i = 0; i < n; i++)
        w->vec[i] = w->y[i] - w->dd[i] * safer_s(mode[i]);
    double mean = matprod_1xn(w->covK, w->vec, n);

    /* W <- ctx$d * safer_s(mode) * safer_s(-mode); sqrtW <- sqrt(W) */
    for (int i = 0; i < n; i++)
        w->U[i] = sqrt(w->dd[i] * safer_s(mode[i]) * safer_s(-mode[i]));
    const double *sw = w->U;

    /* L <- t(chol(diag(n) + outer(sqrtW, sqrtW) * K)) */
    for (int jj = 0; jj < n; jj++)
        for (int i = 0; i < n; i++)
            w->M[i + (size_t) jj * n] = (i == jj ? 1.0 : 0.0) + (sw[i] * sw[jj]) * w->K[i + (size_t) jj * n];
    int info = 0;
    F77_CALL(dpotrf)("U", &n, w->M, &n, &info FCONE);
    if (info != 0) { err[1] = info; return GP_ERR_POTRF; }
    for (int jj = 0; jj < n; jj++)           /* chol() zeroes below the diagonal */
        for (int i = 0; i < n; i++)
            w->L[jj + (size_t) i * n] = i <= jj ? w->M[i + (size_t) jj * n] : 0.0;

    /* v <- forwardsolve(L, outer(sqrtW, rep(1, 1)) * covK): backsolve's dtrsm */
    for (int i = 0; i < n; i++) {
        if (w->L[i + (size_t) i * n] == 0.0) { err[1] = i + 1; return GP_ERR_SINGULAR; }
        w->v[i] = (sw[i] * 1.0) * w->covK[i];
    }
    int ncb = 1;
    double one = 1.0;
    F77_CALL(dtrsm)("L", "L", "N", "N", &n, &ncb, &one, w->L, &n, w->v, &n
        FCONE FCONE FCONE FCONE);

    /* cov.new <- outer(Xnew, Xnew, K_func) - t(v) %*% v */
    double cov = kfun(j->kernel, site, site, j->a, j->b, j->c, j->d) - matprod_1xn(w->v, w->v, n);
    if (ISNAN(mean) || ISNAN(cov)) return GP_ERR_NA;

    j->mu[s] = mean;
    j->sd[s] = sqrt(cov);
    return 0;
}

#define SITES_PER_GRAB 16

/* Limit OpenMP (as used by an OpenMP-threaded BLAS) to one thread in the
 * calling thread, if an OpenMP runtime is loaded. */
static void omp_single_thread_here(void)
{
    void (*set)(int) = (void (*)(int)) dlsym(RTLD_DEFAULT, "omp_set_num_threads");
    if (set != NULL) set(1);
}

/* Run the work on R's own thread with OpenMP limited to one thread, as on
 * the created threads, so that results never depend on the caller's BLAS
 * threads (a threaded dpotrf() can differ in the last bits); R's limit is
 * restored afterwards. */
static void *worker(void *arg);
static void run_on_this_thread(void *arg)
{
    void (*set)(int) = (void (*)(int)) dlsym(RTLD_DEFAULT, "omp_set_num_threads");
    int (*get)(void) = (int (*)(void)) dlsym(RTLD_DEFAULT, "omp_get_max_threads");
    int old = (set != NULL && get != NULL) ? get() : -1;
    if (old > 1) set(1);
    worker(arg);
    if (old > 1) set(old);
}

static void *worker(void *arg)
{
    gp_job *j = arg;
    gp_work w;
    int err[2] = {0, 0};
    if (!work_alloc(&w, 2 * j->maxh + 10)) {
        pthread_mutex_lock(&j->lock);
        if (j->err[0] == 0) { j->err[0] = GP_ERR_ALLOC; j->err_site = -1; }
        pthread_mutex_unlock(&j->lock);
        work_free(&w);
        return NULL;
    }
    for (;;) {
        pthread_mutex_lock(&j->lock);
        /* after an error, finish only the sites before it, so the error
         * reported is the first in site order, as in R */
        int start = j->next;
        j->next = start + SITES_PER_GRAB;
        if (j->err[0] != 0 && start > j->err_site) start = j->nsites;
        pthread_mutex_unlock(&j->lock);
        if (start >= j->nsites) break;
        int end = start + SITES_PER_GRAB < j->nsites ? start + SITES_PER_GRAB : j->nsites;
        for (int s = start; s < end; s++) {
            err[0] = err[1] = 0;
            int e = one_site(j, &w, s, err);
            if (e != 0) {
                pthread_mutex_lock(&j->lock);
                /* keep the first failing site in site order, as R would */
                if (j->err[0] == 0 || s < j->err_site) {
                    j->err[0] = e; j->err[1] = err[1]; j->err_site = s;
                }
                pthread_mutex_unlock(&j->lock);
                break;
            }
        }
    }
    work_free(&w);
    return NULL;
}

/* Entry of the threads created below (not R's thread, whose OpenMP limit is
 * left alone). */
static void *worker_thread(void *arg)
{
    omp_single_thread_here();
    return worker(arg);
}

/* scantk.h */
int sk_infer_gp_sites(const double *spos, int nsites, const int *hpos, const int *hap1,
    const int *hap2, int nh, const double *params, double flank, int maxh, int maxit,
    int nthreads, int kernel, double *out, sk_err *err)
{
    gp_job j;
    memset(&j, 0, sizeof(j));
    j.spos = spos; j.nsites = nsites;
    j.hpos = hpos; j.hap1 = hap1; j.hap2 = hap2;
    j.nh = nh;
    j.a = params[0]; j.b = params[1];
    j.c = params[2]; j.d = params[3];
    j.kernel = kernel;
    if (!ab_kernel_valid(j.kernel)) return sk_fail(err, SK_ERR_INPUT, "infer_gp_sites: unknown kernel code %d", j.kernel);
    j.flank = flank; j.maxh = maxh; j.maxit = maxit;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > j.nsites) nthreads = j.nsites > 0 ? j.nsites : 1;

    j.mu = out; j.sd = out + j.nsites;
    pthread_mutex_init(&j.lock, NULL);

    if (nthreads == 1) {
        run_on_this_thread(&j);
    } else {
        pthread_t *t = (pthread_t *) malloc(nthreads * sizeof(pthread_t));
        int started = 0;
        if (t != NULL)
            for (; started < nthreads; started++)
                if (pthread_create(&t[started], NULL, worker_thread, &j) != 0) break;
        if (started == 0) run_on_this_thread(&j);
        for (int i = 0; i < started; i++)
            pthread_join(t[i], NULL);
        free(t);
    }
    pthread_mutex_destroy(&j.lock);

    if (j.err[0] != 0) {
        int e[2] = { j.err[0], j.err[1] };
        if (e[0] < 100)
            return sk_laplace_fail(err, e, j.maxit);
        if (e[0] == GP_ERR_POTRF)
            return sk_fail(err, SK_ERR_NUMERIC, "the leading minor of order %d is not positive", e[1]);
        if (e[0] == GP_ERR_SINGULAR)
            return sk_fail(err, SK_ERR_NUMERIC, "singular matrix in 'backsolve'. First zero in diagonal [%d]", e[1]);
        if (e[0] == GP_ERR_NA)
            return sk_fail(err, SK_ERR_NUMERIC, "NA values predicted");
        return sk_fail(err, SK_ERR_ALLOC, "infer_gp_sites: out of memory");
    }
    return 0;
}
