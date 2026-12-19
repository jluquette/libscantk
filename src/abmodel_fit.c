/*
 * AB model fitting: the approximate log-likelihood (abmodel_approx_logp())
 * of many parameter sets at once, on threads.
 *
 * Each parameter set's logp is the sum, in block order, of
 * laplace_approx_core() over consecutive blocks of `chunk` SNPs, exactly as
 * laplace_approx_chunk_cpu() computes it for one set. The core rewrites
 * every buffer before reading it, so a set's logp does not depend on which
 * thread computes it or on what that thread computed before. Each thread
 * limits an OpenMP-threaded BLAS to one thread, as the future workers did
 * (single_thread_blas()), so the LAPACK results are the same bits.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE   /* RTLD_DEFAULT on Linux */
#endif
#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>
#include "laplace.h"

typedef struct {
    int chunk, len, maxit, n, kernel;
    const double *params;   /* n x 4, column-major: a, b, c, d */
    int *x, *y, *d;
    double *logp;
    int next;               /* next set to take */
    int err[2], err_set;    /* first failure in set order */
    int alloc_failed;
    pthread_mutex_t lock;
} fit_job;

#define SETS_PER_GRAB 8

static void omp_one_thread(void)
{
    void (*set)(int) = (void (*)(int)) dlsym(RTLD_DEFAULT, "omp_set_num_threads");
    if (set != NULL) set(1);
}

static void *fit_worker(void *arg)
{
    fit_job *j = arg;
    int c = j->chunk;
    double *buf = (double *) malloc(sizeof(double) * (4 * (size_t) c + 2 * (size_t) c * c));
    if (buf == NULL) {
        pthread_mutex_lock(&j->lock);
        j->alloc_failed = 1;
        pthread_mutex_unlock(&j->lock);
        return NULL;
    }
    double *U = buf, *V = U + c, *B = V + c, *sqrtW = B + c, *K = sqrtW + c, *A = K + (size_t) c * c;
    for (;;) {
        pthread_mutex_lock(&j->lock);
        int start = j->next;
        j->next = start + SETS_PER_GRAB;
        /* after a failure, finish only the sets before it */
        if (j->err[0] != 0 && start > j->err_set) start = j->n;
        pthread_mutex_unlock(&j->lock);
        if (start >= j->n) break;
        int end = start + SETS_PER_GRAB < j->n ? start + SETS_PER_GRAB : j->n;
        for (int s = start; s < end; s++) {
            double a = j->params[s], b = j->params[s + j->n],
                cc = j->params[s + 2 * j->n], d = j->params[s + 3 * j->n];
            double logp = 0;
            int err[2] = {0, 0};
            for (int i = 0; i * c < j->len; ++i) {
                int thislen = (c < j->len - i * c) ? c : j->len - i * c;
                double l = laplace_approx_core(j->kernel, a, b, cc, d,
                    j->x + i * c, j->y + i * c, j->d + i * c, thislen,
                    U, V, B, sqrtW, K, A, j->maxit, err);
                if (err[0] != 0) break;
                logp += l;
            }
            if (err[0] != 0) {
                pthread_mutex_lock(&j->lock);
                if (j->err[0] == 0 || s < j->err_set) {
                    j->err[0] = err[0]; j->err[1] = err[1]; j->err_set = s;
                }
                pthread_mutex_unlock(&j->lock);
                break;
            }
            j->logp[s] = logp;
        }
    }
    free(buf);
    return NULL;
}

static void *fit_worker_thread(void *arg)
{
    omp_one_thread();
    return fit_worker(arg);
}

/* Run on R's thread with OpenMP limited to one thread, then restore. */
static void fit_on_this_thread(fit_job *j)
{
    void (*set)(int) = (void (*)(int)) dlsym(RTLD_DEFAULT, "omp_set_num_threads");
    int (*get)(void) = (int (*)(void)) dlsym(RTLD_DEFAULT, "omp_get_max_threads");
    int old = (set != NULL && get != NULL) ? get() : -1;
    if (old > 1) set(1);
    fit_worker(j);
    if (old > 1) set(old);
}

/* scantk.h */
int sk_abmodel_logp_many(int chunk, const double *params, int np, const int *x, const int *y,
    const int *d, int len, int maxit, int nthreads, int kernel, double *logp, sk_err *err)
{
    fit_job j;
    j.kernel = kernel;
    j.chunk = chunk;
    j.n = np;
    j.params = params;
    j.x = (int *) x; j.y = (int *) y; j.d = (int *) d;
    j.len = len;
    j.maxit = maxit;
    j.next = 0; j.err[0] = j.err[1] = 0; j.err_set = -1; j.alloc_failed = 0;
    if (j.chunk < 1) return sk_fail(err, SK_ERR_INPUT, "abmodel_logp_many: chunk must be positive");
    if (nthreads < 1) nthreads = 1;
    if (nthreads > j.n) nthreads = j.n > 0 ? j.n : 1;

    j.logp = logp;
    pthread_mutex_init(&j.lock, NULL);
    if (nthreads == 1) {
        fit_on_this_thread(&j);
    } else {
        pthread_t *t = (pthread_t *) malloc(nthreads * sizeof(pthread_t));
        int started = 0;
        if (t != NULL)
            for (; started < nthreads; started++)
                if (pthread_create(&t[started], NULL, fit_worker_thread, &j) != 0) break;
        if (started == 0) fit_on_this_thread(&j);
        for (int i = 0; i < started; i++)
            pthread_join(t[i], NULL);
        free(t);
    }
    pthread_mutex_destroy(&j.lock);
    if (j.err[0] != 0)
        return sk_laplace_fail(err, j.err, j.maxit);
    if (j.alloc_failed)
        return sk_fail(err, SK_ERR_ALLOC, "abmodel_logp_many: out of memory");
    return 0;
}
