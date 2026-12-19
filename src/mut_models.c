/*
 * Mutation model p-values and betas, threaded: the per-site work of
 * compute_pvs_and_betas() (R/compute.R) in C. For each site it builds the
 * tables of mut_model_tables() (true mutation, lysis artifact and MDA
 * artifact models over 0..dp alt reads, each by Gauss-Hermite quadrature in
 * dreads()) and sums them into abc.pv, lysis.pv, lysis.beta, mda.pv and
 * mda.beta.
 *
 * Results must be bit-identical to the R code, so every step repeats R's
 * arithmetic in R's order: dbinom() is the caller's (r-scan2 passes R's own,
 * Rmath's), and sum() is
 * accumulated in long double as R's rsum() does. Sites are independent, so
 * the number of threads does not change any result. Thread workers touch no
 * R object; the caller handles sites with missing or out-of-range values in
 * R (see compute_pvs_and_betas()).
 */
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include "sk_internal.h"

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

typedef struct {
    const double *alt, *dp, *mu, *sd;
    const int *todo;   /* nonzero: compute this site here */
    sk_dbinom_fn dbinom;
    int n;
    const double *ghx, *ghw; int nq;
    double *out;       /* n x 5, column-major */
    int *bad;          /* set when a result is not finite: redo in R */
    int maxdp;
    int next;
    pthread_mutex_t lock;
    int alloc_failed;
} mm_job;

/* R's sum() of doubles (rsum): long double accumulator. */
static double r_sum_finish(long double s)
{
    if (s > DBL_MAX) return R_PosInf;
    if (s < -DBL_MAX) return R_NegInf;
    return (double) s;
}

/* dreads(ys=0..d, d, gp.mu=mu, gp.sd=sd, factor) into out[0..d].
 * prob[] receives 1/(factor*(1+exp(-b))) at each node (scratch). */
static void dreads(const mm_job *j, int d, double mu, double sd, double factor,
    double *prob, double *out)
{
    /* b <- sqrt(2)*gp.sd*x + gp.mu, left to right as R evaluates it */
    double s2sd = sqrt(2.0) * sd;
    for (int k = 0; k < j->nq; k++) {
        double b = s2sd * j->ghx[k] + mu;
        prob[k] = 1 / (factor * (1 + exp(-b)));
    }
    double lpi2 = log(M_PI) / 2;
    for (int y = 0; y <= d; y++) {
        /* ghQuad(): sum(rule$w * f(rule$x)) */
        long double s = 0.0;
        for (int k = 0; k < j->nq; k++) {
            double f = exp(j->dbinom((double) y, (double) d, prob[k], 1) - lpi2);
            s += j->ghw[k] * f;
        }
        out[y] = r_sum_finish(s);
    }
}

/* sum(val[key <= key[at]]) */
static double sum_le(const double *val, const double *key, int n, int at)
{
    long double s = 0.0;
    double t = key[at];
    for (int i = 0; i < n; i++)
        if (key[i] <= t) s += val[i];
    return r_sum_finish(s);
}

static void one_site(mm_job *j, int i, double *buf)
{
    int d = (int) j->dp[i], a = (int) j->alt[i], n = d + 1;
    double mu = j->mu[i], sd = j->sd[i];
    double *prob = buf, *mut = prob + j->nq, *t1 = mut + n, *t2 = t1 + n,
        *pre = t2 + n, *mda = pre + n;

    dreads(j, d, mu, sd, 1, prob, mut);
    dreads(j, d, mu, sd, 2, prob, t1);
    dreads(j, d, -mu, sd, 2, prob, t2);
    for (int y = 0; y < n; y++) pre[y] = (t1[y] + t2[y]) / 2;
    dreads(j, d, mu, sd, 4, prob, t1);
    dreads(j, d, -mu, sd, 4, prob, t2);
    for (int y = 0; y < n; y++) mda[y] = (t1[y] + t2[y]) / 2;

    double r[5];
    r[0] = sum_le(mut, mut, n, a);   /* abc.pv */
    r[1] = sum_le(pre, pre, n, a);   /* lysis.pv */
    r[2] = sum_le(mut, pre, n, a);   /* lysis.beta */
    r[3] = sum_le(mda, mda, n, a);   /* mda.pv */
    r[4] = sum_le(mut, mda, n, a);   /* mda.beta */
    int ok = 1;
    for (int c = 0; c < 5; c++) {
        j->out[i + (size_t) c * j->n] = r[c];
        if (!R_FINITE(r[c])) ok = 0;
    }
    /* any NaN in the tables makes R's comparisons NA: let R redo the site */
    for (int y = 0; y < n && ok; y++)
        if (ISNAN(mut[y]) || ISNAN(pre[y]) || ISNAN(mda[y])) ok = 0;
    if (!ok) j->bad[i] = 1;
}

#define SITES_PER_GRAB 32

static void *worker(void *arg)
{
    mm_job *j = arg;
    double *buf = malloc(((size_t) j->nq + 6 * ((size_t) j->maxdp + 1)) * sizeof(double));
    if (buf == NULL) {
        pthread_mutex_lock(&j->lock);
        j->alloc_failed = 1;
        pthread_mutex_unlock(&j->lock);
        return NULL;
    }
    for (;;) {
        pthread_mutex_lock(&j->lock);
        int start = j->alloc_failed ? j->n : j->next;
        j->next = start + SITES_PER_GRAB;
        pthread_mutex_unlock(&j->lock);
        if (start >= j->n) break;
        int end = start + SITES_PER_GRAB < j->n ? start + SITES_PER_GRAB : j->n;
        for (int i = start; i < end; i++)
            if (j->todo[i]) one_site(j, i, buf);
    }
    free(buf);
    return NULL;
}

/* scantk.h */
int sk_mut_model_pvs(const double *alt, const double *dp, const double *mu, const double *sd,
    const int *todo, int n, const double *ghx, const double *ghw, int nq, int nthreads,
    sk_dbinom_fn dbinom, double *out, int *redo, sk_err *err)
{
    mm_job j;
    memset(&j, 0, sizeof(j));
    j.n = n;
    j.alt = alt; j.dp = dp; j.mu = mu; j.sd = sd;
    j.todo = todo;
    j.dbinom = dbinom;
    j.ghx = ghx; j.ghw = ghw; j.nq = nq;
    for (int i = 0; i < j.n; i++)
        if (j.todo[i] && j.dp[i] > j.maxdp) j.maxdp = (int) j.dp[i];
    memset(redo, 0, (j.n > 0 ? j.n : 0) * sizeof(int));
    j.out = out; j.bad = redo;

    if (nthreads < 1) nthreads = 1;
    pthread_mutex_init(&j.lock, NULL);
    if (nthreads == 1 || j.n < 2) {
        worker(&j);
    } else {
        pthread_t *t = (pthread_t *) malloc(nthreads * sizeof(pthread_t));
        int started = 0;
        if (t != NULL)
            for (; started < nthreads; started++)
                if (pthread_create(&t[started], NULL, worker, &j) != 0) break;
        if (started == 0) worker(&j);
        for (int k = 0; k < started; k++) pthread_join(t[k], NULL);
        free(t);
    }
    pthread_mutex_destroy(&j.lock);
    if (j.alloc_failed) return sk_fail(err, SK_ERR_ALLOC, "mut_model_pvs: out of memory");
    return 0;
}
