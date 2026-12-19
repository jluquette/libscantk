/*
 * Gradient-based fitting of the allele balance (AB) model, and AB estimation by Kalman filter.
 *
 * The model: hap1 read counts y_i at training hSNPs are Binomial(d_i, logistic(f_i)), and the latent AB f is a
 * Gaussian process along the chromosome with covariance exp(a) k(r; b) + exp(c) k(r; d) (abkernel.h). The log
 * marginal likelihood is approximated by the Laplace method (Rasmussen & Williams, Algorithm 3.1; the
 * binomial coefficients are left out, as SCAN2 always has). Two ways to compute it ("likelihoods"):
 *
 *   tiles   dense, independently in blocks (tiles) of consecutive hSNPs, any kernel: SCAN2's approximation.
 *           Gradient: R&W Algorithm 5.1, analytic.
 *   kalman  whole chromosomes, Matern kernels only, O(n): each Newton step of the Laplace method is one Kalman
 *           filter + smoother pass on pseudo-observations (ab_kalman_pass.h; Nickisch, Solin & Grigorievskiy
 *           2018). Gradient: the explicit term and the mode-shift term, each from fixed-data passes by central
 *           differences.
 *
 * The fit: score a set of random parameter points (from R) with the cheap objective (Newton from f = 0), then
 * run a projected BFGS from the best few, keep the best result. Parameters are theta = (a, log10 b, c, log10 d),
 * kept inside the box [AB_LO, AB_HI]. Points and starts run on separate threads; each thread has its own
 * working memory, and the results do not depend on the number of threads.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE   /* RTLD_DEFAULT on Linux */
#endif
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include "abkernel.h"
#include "sk_internal.h"

#define LIK_TILES  0
#define LIK_KALMAN 1

/* the box for theta = (a, log10 b, c, log10 d): b, d from 10 bp to 100 kb / 10 Mb */
static const double AB_LO[4] = {-8, 1, -8, 1}, AB_HI[4] = {3, 5, 3, 7};

/* ------------------------------------------------------------------------------------------------------------
 * Data
 */
typedef struct {
    int likelihood, kernel, n;
    const double *x, *y, *d;    /* position, hap1 count, depth */
    const int *seg;             /* 1 where an independent block (tile, or chromosome) starts */
    int nblk, maxblk;
    int *bstart;                /* nblk + 1 block starts */
} AbData;

/* ------------------------------------------------------------------------------------------------------------
 * Kalman working memory and passes
 */
typedef struct { double s[2], lam[2]; } KKern;

typedef struct {
    int n, P;
    const double *X, *Y, *D;
    const int *seg;
    double *cA[2], *cQ[2], clam[2];         /* transition cache per component */
    double *PH, *HX, *HPH, *SI, *E;         /* per-row filter results */
    double *F, *G1, *W, *YT, *MEAN, *VAR, *cc, *mp, *mn;
    int have_f;
} KW;

/* unit-variance stationary covariance and nilpotent N of one Matern component (P x P, row-major) */
static void kw_comp_mats(int P, double *Pn, double *N)
{
    memset(Pn, 0, sizeof(double) * P * P); memset(N, 0, sizeof(double) * P * P);
    if (P == 1) { Pn[0] = 1; }
    if (P == 2) { Pn[0] = 1; Pn[3] = 1; const double n2[4] = {1, 1, -1, -1}; memcpy(N, n2, sizeof n2); }
    if (P == 3) {
        const double p3[9] = {1, 0, -1.0 / 3, 0, 1.0 / 3, 0, -1.0 / 3, 0, 1};
        const double n3[9] = {1, 1, 0, 0, 1, 1, -1, -3, -2};
        memcpy(Pn, p3, sizeof p3); memcpy(N, n3, sizeof n3);
    }
}

#define PN 1
#include "ab_kalman_pass.h"
#undef PN
#define PN 2
#include "ab_kalman_pass.h"
#undef PN
#define PN 3
#include "ab_kalman_pass.h"
#undef PN

static double kw_pass(KW *w, const KKern *k, const double *yt, const double *wt, double *mean, double *var)
{
    return w->P == 1 ? kw_pass_1(w, k, yt, wt, mean, var)
         : w->P == 2 ? kw_pass_2(w, k, yt, wt, mean, var) : kw_pass_3(w, k, yt, wt, mean, var);
}

static KKern kkern_of(int kernel, const double *th)
{
    KKern k;
    const double c = sqrt((double) kernel);      /* sqrt(2 nu); the kernel code is 2 nu */
    k.s[0] = exp(th[0]); k.lam[0] = c / pow(10, th[1]);
    k.s[1] = exp(th[2]); k.lam[1] = c / pow(10, th[3]);
    return k;
}

static void kw_free(KW *w)
{
    for (int c = 0; c < 2; c++) { free(w->cA[c]); free(w->cQ[c]); }
    free(w->PH); free(w->HX); free(w->HPH); free(w->SI); free(w->E);
    free(w->F); free(w->G1); free(w->W); free(w->YT); free(w->MEAN); free(w->VAR); free(w->cc); free(w->mp); free(w->mn);
    memset(w, 0, sizeof *w);
}

static int kw_alloc(KW *w, const AbData *D)
{
    memset(w, 0, sizeof *w);
    const size_t n = D->n;
    w->n = D->n; w->P = (D->kernel + 1) / 2;
    w->X = D->x; w->Y = D->y; w->D = D->d; w->seg = D->seg;
    w->clam[0] = w->clam[1] = NAN;
    int ok = 1;
    for (int c = 0; c < 2; c++) {
        ok &= (w->cA[c] = calloc(n * w->P * w->P, sizeof(double))) != NULL;
        ok &= (w->cQ[c] = calloc(n * w->P * w->P, sizeof(double))) != NULL;
    }
    double **v[] = {&w->HX, &w->HPH, &w->SI, &w->E, &w->F, &w->G1, &w->W, &w->YT, &w->MEAN, &w->VAR, &w->cc, &w->mp, &w->mn};
    for (size_t i = 0; i < sizeof v / sizeof v[0]; i++) ok &= (*v[i] = calloc(n, sizeof(double))) != NULL;
    ok &= (w->PH = calloc(n * 2 * w->P, sizeof(double))) != NULL;
    if (!ok) { kw_free(w); return -1; }
    return 0;
}

static void kw_pseudo(KW *w, const double *f)
{
    for (int i = 0; i < w->n; i++) {
        if (w->D[i] <= 0) { w->W[i] = 0; w->G1[i] = 0; w->YT[i] = 0; continue; }
        const double s = 1 / (1 + exp(-f[i]));
        w->G1[i] = w->Y[i] - w->D[i] * s; w->W[i] = w->D[i] * s * (1 - s);
        w->YT[i] = f[i] + w->G1[i] / w->W[i];
    }
}

/* Newton to the mode (warm-started from the last mode unless cold); returns log q, NAN if no convergence.
 * Leaves the pseudo-observations at the mode in YT, W. */
static double kw_laplace(KW *w, int kernel, const double *th, int cold)
{
    const KKern k = kkern_of(kernel, th);
    const int n = w->n;
    if (cold || !w->have_f) memset(w->F, 0, n * sizeof(double));
    double ll = 0;
    int it, conv = 0;
    for (it = 0; it < 200; it++) {
        kw_pseudo(w, w->F);
        ll = kw_pass(w, &k, w->YT, w->W, w->MEAN, NULL);
        double dmax = 0;
        for (int i = 0; i < n; i++) dmax = fmax(dmax, fabs(w->MEAN[i] - w->F[i]));
        if (!(dmax >= 1e-10)) { conv = !isnan(dmax); break; }    /* converged: F's pseudo-observations and ll are current */
        const double step = it < 30 ? 1.0 : 0.5;                  /* damp if slow */
        for (int i = 0; i < n; i++) w->F[i] += step * (w->MEAN[i] - w->F[i]);
    }
    if (!conv) { w->have_f = 0; return NAN; }
    w->have_f = 1;
    double s = 0, nobs = 0, lpy = 0;
    for (int i = 0; i < n; i++) {
        if (w->W[i] > 0) { s += w->G1[i] * w->G1[i] / (2 * w->W[i]) - 0.5 * log(w->W[i]); nobs++; }
        if (w->D[i] > 0) lpy += w->F[i] * w->Y[i] - w->D[i] * log1p(exp(w->F[i]));
    }
    return lpy + ll + s + 0.5 * nobs * log(2 * M_PI);
}

/* gradient of log q at the mode found by the last kw_laplace() at the same theta */
static void kw_gradient(KW *w, int kernel, const double *th, double *g)
{
    const double h = 1e-5;
    const int n = w->n;
    const KKern k0 = kkern_of(kernel, th);
    kw_pass(w, &k0, w->YT, w->W, w->MEAN, w->VAR);     /* posterior variances at the mode */
    for (int i = 0; i < n; i++) {
        if (w->D[i] <= 0) { w->cc[i] = 0; continue; }
        const double s = 1 / (1 + exp(-w->F[i]));
        const double d3 = -w->D[i] * s * (1 - s) * (1 - 2 * s);
        w->cc[i] = 0.5 * w->VAR[i] * d3;     /* d(-1/2 log|B|)/df_i = -1/2 var_i dW_i/df_i, dW/df = -d3 */
    }
    for (int p = 0; p < 4; p++) {
        double tp[4], tn[4];
        memcpy(tp, th, sizeof tp); memcpy(tn, th, sizeof tn); tp[p] += h; tn[p] -= h;
        const KKern kp = kkern_of(kernel, tp), kn = kkern_of(kernel, tn);
        const double lp = kw_pass(w, &kp, w->YT, w->W, w->mp, NULL), ln = kw_pass(w, &kn, w->YT, w->W, w->mn, NULL);
        double imp = 0;
        for (int i = 0; i < n; i++) imp += w->cc[i] * (w->mp[i] - w->mn[i]) / (2 * h);
        g[p] = (lp - ln) / (2 * h) + imp;
    }
}

/* ------------------------------------------------------------------------------------------------------------
 * Tiles (dense)
 */
typedef struct {
    int m;                                    /* largest block */
    double *f; int *have;                     /* warm start per row, per block */
    double *K, *K1, *K2, *L, *M, *D1, *D2, *R; /* m x m */
    double *vec;                              /* 12 m */
} TW;

static void tw_free(TW *t)
{
    free(t->f); free(t->have); free(t->K); free(t->K1); free(t->K2); free(t->L); free(t->M); free(t->D1); free(t->D2);
    free(t->R); free(t->vec);
    memset(t, 0, sizeof *t);
}

static int tw_alloc(TW *t, const AbData *D)
{
    memset(t, 0, sizeof *t);
    const size_t m = D->maxblk, mm = m * m;
    t->m = D->maxblk;
    int ok = (t->f = calloc(D->n, sizeof(double))) != NULL;
    ok &= (t->have = calloc(D->nblk, sizeof(int))) != NULL;
    double **v[] = {&t->K, &t->K1, &t->K2, &t->L, &t->M, &t->D1, &t->D2, &t->R};
    for (size_t i = 0; i < sizeof v / sizeof v[0]; i++) ok &= (*v[i] = malloc(mm * sizeof(double))) != NULL;
    ok &= (t->vec = malloc(12 * m * sizeof(double))) != NULL;
    if (!ok) { tw_free(t); return -1; }
    return 0;
}

/*
 * One block: Laplace log q and, if grad, its gradient. Column-major n x n matrices.
 * cold: Newton from f = 0 with SCAN2's stopping rule (relative change of log q < sqrt(eps), at most 50 steps),
 * as SCAN2's grid search computes it; otherwise warm-started from the block's last mode, to |df| < 1e-9.
 */
static double tile_logp(TW *t, const AbData *D, int blk, const double *th, double *grad, int cold)
{
    const int lo = D->bstart[blk], n = D->bstart[blk + 1] - lo, kernel = D->kernel;
    const double *x = D->x + lo, *y = D->y + lo, *dd = D->d + lo;
    const double a = th[0], b = pow(10, th[1]), c = th[2], dl = pow(10, th[3]);
    double *K = t->K, *K1 = t->K1, *K2 = t->K2, *L = t->L, *M = t->M, *D1 = t->D1, *D2 = t->D2, *R = t->R;
    double *f = t->vec, *sw = f + t->m, *g = sw + t->m, *bv = g + t->m, *u = bv + t->m, *av = u + t->m,
        *fold = av + t->m, *d3 = fold + t->m, *s2 = d3 + t->m, *Ca = s2 + t->m, *bj = Ca + t->m, *Rb = bj + t->m;
    double *KRb = fold;                         /* fold is free once Newton is done */
    const double ea = exp(a), ec = exp(c);
    for (int j = 0; j < n; j++)
        for (int i = j; i < n; i++) {
            const double r = x[i] - x[j];
            double d1, d2;
            const double k1 = ea * ab_kern(kernel, r, b, &d1), k2 = ec * ab_kern(kernel, r, dl, &d2);
            D1[i + j * n] = D1[j + i * n] = ea * d1;
            D2[i + j * n] = D2[j + i * n] = ec * d2;
            K1[i + j * n] = K1[j + i * n] = k1;
            K2[i + j * n] = K2[j + i * n] = k2;
            K[i + j * n] = K[j + i * n] = k1 + k2;
        }
    const int warm = !cold && t->have[blk];
    for (int i = 0; i < n; i++) f[i] = warm ? t->f[lo + i] : 0.0;

    int nn = n, info, one = 1, inc = 1;
    double done = 1.0, dzero = 0.0;
    double logp = -1, last = -INFINITY;
    const double tol = sqrt(2.2e-16);
    for (int it = 1; ; it++) {
        for (int i = 0; i < n; i++) {
            const double s = 1.0 / (1.0 + exp(-f[i])), w = dd[i] * s * (1 - s);
            sw[i] = sqrt(w); g[i] = y[i] - dd[i] * s; bv[i] = w * f[i] + g[i];
        }
        for (int j = 0; j < n; j++)
            for (int i = j; i < n; i++) L[i + j * n] = sw[i] * sw[j] * K[i + j * n] + (i == j);
        F77_CALL(dpotrf)("L", &nn, L, &nn, &info FCONE);
        if (info) return NAN;
        /* av = b - sqrtW L' \ (L \ (sqrtW K b)) */
        F77_CALL(dsymv)("L", &nn, &done, K, &nn, bv, &inc, &dzero, u, &inc FCONE);
        for (int i = 0; i < n; i++) u[i] *= sw[i];
        F77_CALL(dpotrs)("L", &nn, &one, L, &nn, u, &nn, &info FCONE);
        for (int i = 0; i < n; i++) av[i] = bv[i] - sw[i] * u[i];
        memcpy(fold, f, n * sizeof(double));
        F77_CALL(dsymv)("L", &nn, &done, K, &nn, av, &inc, &dzero, f, &inc FCONE);
        double df = 0;
        for (int i = 0; i < n; i++) df = fmax(df, fabs(f[i] - fold[i]));
        last = logp;
        logp = 0;
        for (int i = 0; i < n; i++)
            logp += -av[i] * f[i] / 2.0 + (f[i] * y[i] - dd[i] * log1p(exp(f[i]))) - log(L[i + i * n]);
        if (cold ? !(fabs((logp - last) / logp) > tol && it < 50) : (df < 1e-9 || it >= 100)) break;
    }
    if (!isfinite(logp)) return NAN;
    if (!cold) { memcpy(t->f + lo, f, n * sizeof(double)); t->have[blk] = 1; }
    if (!grad) return logp;

    /* R&W Algorithm 5.1 at the mode f */
    for (int i = 0; i < n; i++) {
        const double s = 1.0 / (1.0 + exp(-f[i])), w = dd[i] * s * (1 - s);
        sw[i] = sqrt(w); g[i] = y[i] - dd[i] * s; bv[i] = w * f[i] + g[i];
        d3[i] = -dd[i] * s * (1 - s) * (1 - 2 * s);
    }
    for (int j = 0; j < n; j++)
        for (int i = j; i < n; i++) L[i + j * n] = sw[i] * sw[j] * K[i + j * n] + (i == j);
    F77_CALL(dpotrf)("L", &nn, L, &nn, &info FCONE);
    if (info) return NAN;
    F77_CALL(dsymv)("L", &nn, &done, K, &nn, bv, &inc, &dzero, u, &inc FCONE);
    for (int i = 0; i < n; i++) u[i] *= sw[i];
    F77_CALL(dpotrs)("L", &nn, &one, L, &nn, u, &nn, &info FCONE);
    for (int i = 0; i < n; i++) av[i] = bv[i] - sw[i] * u[i];
    /* R = sqrtW (L L')^{-1} sqrtW */
    memcpy(R, L, sizeof(double) * n * n);
    F77_CALL(dpotri)("L", &nn, R, &nn, &info FCONE);
    if (info) return NAN;
    for (int j = 0; j < n; j++)
        for (int i = j; i < n; i++) { const double v = sw[i] * sw[j] * R[i + j * n]; R[i + j * n] = R[j + i * n] = v; }
    /* C = L \ (sqrtW K); s2 = -1/2 diag(K - C'C) d3 */
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) M[i + j * n] = sw[i] * K[i + j * n];
    F77_CALL(dtrsm)("L", "L", "N", "N", &nn, &nn, &done, L, &nn, M, &nn FCONE FCONE FCONE FCONE);
    for (int j = 0; j < n; j++) {
        double cc = 0;
        for (int i = 0; i < n; i++) cc += M[i + j * n] * M[i + j * n];
        s2[j] = -0.5 * (K[j + j * n] - cc) * d3[j];
    }
    /* dK/da = K1, dK/dlog10 b = D1, dK/dc = K2, dK/dlog10 d = D2 */
    const double *Cp[4] = {K1, D1, K2, D2};
    for (int p = 0; p < 4; p++) {
        const double *C = Cp[p];
        double tr = 0, aCa = 0;
        F77_CALL(dsymv)("L", &nn, &done, C, &nn, av, &inc, &dzero, Ca, &inc FCONE);
        for (int i = 0; i < n; i++) aCa += av[i] * Ca[i];
        for (int j = 0; j < n; j++)
            for (int i = 0; i < n; i++) tr += R[i + j * n] * C[j + i * n];
        const double s1 = 0.5 * aCa - 0.5 * tr;
        F77_CALL(dsymv)("L", &nn, &done, C, &nn, g, &inc, &dzero, bj, &inc FCONE);
        F77_CALL(dsymv)("L", &nn, &done, R, &nn, bj, &inc, &dzero, Rb, &inc FCONE);
        F77_CALL(dsymv)("L", &nn, &done, K, &nn, Rb, &inc, &dzero, KRb, &inc FCONE);
        double s23 = 0;
        for (int i = 0; i < n; i++) s23 += s2[i] * (bj[i] - KRb[i]);
        grad[p] = s1 - s23;
    }
    return logp;
}

/* ------------------------------------------------------------------------------------------------------------
 * One objective for the optimizer
 */
typedef struct { const AbData *D; KW kw; TW tw; } AbWork;

static int work_alloc(AbWork *w, const AbData *D)
{
    memset(w, 0, sizeof *w);
    w->D = D;
    return D->likelihood == LIK_KALMAN ? kw_alloc(&w->kw, D) : tw_alloc(&w->tw, D);
}

static void work_free(AbWork *w)
{
    if (w->D->likelihood == LIK_KALMAN) kw_free(&w->kw); else tw_free(&w->tw);
}

static void work_reset(AbWork *w)
{
    if (w->D->likelihood == LIK_KALMAN) w->kw.have_f = 0;
    else memset(w->tw.have, 0, w->D->nblk * sizeof(int));
}

/* log q at theta (and its gradient if grad != NULL). cold: Newton from f = 0 (the screen's objective). */
static double ab_eval(AbWork *w, const double *th, double *grad, int cold)
{
    const AbData *D = w->D;
    if (D->likelihood == LIK_KALMAN) {
        const double v = kw_laplace(&w->kw, D->kernel, th, cold);
        if (grad && !isnan(v)) kw_gradient(&w->kw, D->kernel, th, grad);
        return v;
    }
    double s = 0, gi[4];
    if (grad) memset(grad, 0, 4 * sizeof(double));
    for (int b = 0; b < D->nblk; b++) {
        const double v = tile_logp(&w->tw, D, b, th, grad ? gi : NULL, cold);
        if (isnan(v)) return NAN;
        s += v;
        if (grad) for (int p = 0; p < 4; p++) grad[p] += gi[p];
    }
    return s;
}

/* gradient at theta, where ab_eval(w, th, NULL, 0) was the last evaluation */
static void ab_grad(AbWork *w, const double *th, double *g)
{
    if (w->D->likelihood == LIK_KALMAN) kw_gradient(&w->kw, w->D->kernel, th, g);
    else ab_eval(w, th, g, 0);
}

/*
 * Projected BFGS (maximizing) in [AB_LO, AB_HI]: a coordinate at a bound whose gradient points out of the box is
 * held there (its direction and gradient are zeroed; the inverse Hessian is reset when that set changes);
 * trial points are clipped into the box; Armijo backtracking; stops when the projected gradient is below 1e-3
 * or log q gains less than 1e-8 in a step (after 3 steps). Returns log q at th (NAN on failure); *nev counts
 * evaluations.
 */
static double ab_bfgs(AbWork *w, double *th, int maxit, int *nev)
{
    double H[16], g[4], gp[4], gn[4], thn[4], s[4], yv[4], dir[4];
    int fixed[4] = {0}, fixed_prev[4] = {0};
    for (int i = 0; i < 4; i++) th[i] = fmin(AB_HI[i], fmax(AB_LO[i], th[i]));
    for (int i = 0; i < 16; i++) H[i] = (i % 5 == 0) ? 1e-6 : 0;
    work_reset(w);
    double v = ab_eval(w, th, g, 0);
    (*nev)++;
    if (isnan(v)) return NAN;
    for (int it = 0; it < maxit; it++) {
        int changed = 0;
        for (int i = 0; i < 4; i++) {
            fixed[i] = (th[i] <= AB_LO[i] && g[i] < 0) || (th[i] >= AB_HI[i] && g[i] > 0);
            changed |= fixed[i] != fixed_prev[i]; fixed_prev[i] = fixed[i];
            gp[i] = fixed[i] ? 0 : g[i];
        }
        if (changed) for (int i = 0; i < 16; i++) H[i] = (i % 5 == 0) ? 1e-6 : 0;
        for (int i = 0; i < 4; i++) { dir[i] = 0; if (!fixed[i]) for (int j = 0; j < 4; j++) dir[i] += H[i * 4 + j] * gp[j]; }
        double slope = 0; for (int i = 0; i < 4; i++) slope += dir[i] * gp[i];
        if (slope <= 0) {
            for (int i = 0; i < 16; i++) H[i] = (i % 5 == 0) ? 1e-6 : 0;
            for (int i = 0; i < 4; i++) dir[i] = 1e-6 * gp[i];
        }
        double step = 1, vn = NAN;
        for (int ls = 0; ls < 30; ls++) {
            double gain = 0;
            for (int i = 0; i < 4; i++) { thn[i] = fmin(AB_HI[i], fmax(AB_LO[i], th[i] + step * dir[i])); gain += g[i] * (thn[i] - th[i]); }
            vn = ab_eval(w, thn, NULL, 0);
            (*nev)++;
            if (!isnan(vn) && gain > 0 && vn >= v + 1e-4 * gain) { ab_grad(w, thn, gn); break; }
            step *= 0.5; vn = NAN;
        }
        if (isnan(vn)) {          /* no progress possible: put the warm start back at th */
            ab_eval(w, th, NULL, 0);
            break;
        }
        for (int i = 0; i < 4; i++) { s[i] = thn[i] - th[i]; yv[i] = -(gn[i] - g[i]); }
        double sy = 0; for (int i = 0; i < 4; i++) sy += s[i] * yv[i];
        if (sy > 1e-12) {
            if (H[0] == 1e-6) { double yy = 0; for (int i = 0; i < 4; i++) yy += yv[i] * yv[i]; for (int i = 0; i < 16; i++) H[i] = (i % 5 == 0) ? sy / yy : 0; }
            double Hy[4], yHy = 0;
            for (int i = 0; i < 4; i++) { Hy[i] = 0; for (int j = 0; j < 4; j++) Hy[i] += H[i * 4 + j] * yv[j]; yHy += yv[i] * Hy[i]; }
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++)
                H[i * 4 + j] += (sy + yHy) * s[i] * s[j] / (sy * sy) - (Hy[i] * s[j] + s[i] * Hy[j]) / sy;
        }
        const double dv = vn - v;
        memcpy(th, thn, sizeof thn); memcpy(g, gn, sizeof gn); v = vn;
        double gmax = 0;
        for (int i = 0; i < 4; i++) {
            const int out = (th[i] <= AB_LO[i] && g[i] < 0) || (th[i] >= AB_HI[i] && g[i] > 0);
            if (!out) gmax = fmax(gmax, fabs(g[i]));
        }
        if (gmax < 1e-3 || (dv < 1e-8 && it > 3)) break;
    }
    return v;
}

/* ------------------------------------------------------------------------------------------------------------
 * Threads: a pool of workers, each with its own AbWork, taking items in order
 */
typedef struct {
    const AbData *D;
    int mode;                 /* 0 evaluate points cold, 1 BFGS from starts */
    int nitem;
    double *th;               /* nitem x 4, row-major: theta */
    double *out;              /* nitem logq */
    int *nev;                 /* per item evaluations */
    int maxit;
    int next, failed;
    pthread_mutex_t lock;
} Pool;

static void omp_one_thread(void)
{
    void (*set)(int) = (void (*)(int)) dlsym(RTLD_DEFAULT, "omp_set_num_threads");
    if (set != NULL) set(1);
}

static void *pool_worker(void *arg)
{
    Pool *p = arg;
    AbWork w;
    if (work_alloc(&w, p->D) != 0) {
        pthread_mutex_lock(&p->lock); p->failed = 1; pthread_mutex_unlock(&p->lock);
        return NULL;
    }
    for (;;) {
        pthread_mutex_lock(&p->lock);
        const int i = p->next++;
        pthread_mutex_unlock(&p->lock);
        if (i >= p->nitem) break;
        double *th = p->th + 4 * (size_t) i;
        if (p->mode == 0) {
            work_reset(&w);
            p->out[i] = ab_eval(&w, th, NULL, 1);
            p->nev[i] = 1;
        } else {
            int nev = 0;
            p->out[i] = ab_bfgs(&w, th, p->maxit, &nev);
            p->nev[i] = nev;
        }
    }
    work_free(&w);
    return NULL;
}

static void *pool_worker_thread(void *arg)
{
    omp_one_thread();
    return pool_worker(arg);
}

static int pool_run(Pool *p, int nthreads, sk_err *err)
{
    p->next = 0; p->failed = 0;
    pthread_mutex_init(&p->lock, NULL);
    if (nthreads > p->nitem) nthreads = p->nitem;
    if (nthreads <= 1) {
        void (*set)(int) = (void (*)(int)) dlsym(RTLD_DEFAULT, "omp_set_num_threads");
        int (*get)(void) = (int (*)(void)) dlsym(RTLD_DEFAULT, "omp_get_max_threads");
        int old = (set != NULL && get != NULL) ? get() : -1;
        if (old > 1) set(1);
        pool_worker(p);
        if (old > 1) set(old);
    } else {
        pthread_t *t = (pthread_t *) malloc(nthreads * sizeof(pthread_t));
        int started = 0;
        if (t != NULL)
            for (; started < nthreads; started++)
                if (pthread_create(&t[started], NULL, pool_worker_thread, p) != 0) break;
        if (started == 0) pool_worker(p);
        for (int i = 0; i < started; i++) pthread_join(t[i], NULL);
        free(t);
    }
    pthread_mutex_destroy(&p->lock);
    if (p->failed) return sk_fail(err, SK_ERR_ALLOC, "allele balance model fit: out of memory");
    return 0;
}

/* ------------------------------------------------------------------------------------------------------------
 * Entry points (scantk.h)
 */
int sk_ab_kernel_valid(int kernel)
{
    return ab_kernel_valid(kernel);
}

static int data_init(AbData *D, const double *x, const double *y, const double *d, const int *seg, int n,
    int likelihood, int kernel, sk_err *err)
{
    D->likelihood = likelihood;
    D->kernel = kernel;
    D->n = n;
    D->bstart = NULL;
    if (D->likelihood != LIK_TILES && D->likelihood != LIK_KALMAN)
        return sk_fail(err, SK_ERR_INPUT, "unknown likelihood code %d", D->likelihood);
    if (!ab_kernel_valid(D->kernel)) return sk_fail(err, SK_ERR_INPUT, "unknown kernel code %d", D->kernel);
    if (D->likelihood == LIK_KALMAN && D->kernel == AB_GAUSSIAN)
        return sk_fail(err, SK_ERR_INPUT, "the Kalman likelihood needs a Matern kernel");
    if (D->n < 1) return sk_fail(err, SK_ERR_INPUT, "no training sites");
    D->x = x; D->y = y; D->d = d; D->seg = seg;
    if (!D->seg[0]) return sk_fail(err, SK_ERR_INPUT, "seg[1] must be 1");
    D->nblk = 0;
    for (int i = 0; i < D->n; i++) {
        D->nblk += D->seg[i] != 0;
        if (i > 0 && !D->seg[i] && D->x[i] < D->x[i - 1])
            return sk_fail(err, SK_ERR_INPUT, "positions must be sorted within each block");
    }
    D->bstart = (int *) malloc((D->nblk + 1) * sizeof(int));
    if (D->bstart == NULL) return sk_fail(err, SK_ERR_ALLOC, "allele balance model fit: out of memory");
    int b = 0;
    for (int i = 0; i < D->n; i++) if (D->seg[i]) D->bstart[b++] = i;
    D->bstart[D->nblk] = D->n;
    D->maxblk = 0;
    for (b = 0; b < D->nblk; b++) if (D->bstart[b + 1] - D->bstart[b] > D->maxblk) D->maxblk = D->bstart[b + 1] - D->bstart[b];
    return 0;
}

int sk_ab_logq(const double *x, const double *y, const double *d, const int *seg, int n,
    int likelihood, int kernel, const double *pr, int np, int nthreads, double *logq, sk_err *err)
{
    AbData D;
    int rc = data_init(&D, x, y, d, seg, n, likelihood, kernel, err);
    if (rc != 0) { free(D.bstart); return rc; }
    Pool p;
    memset(&p, 0, sizeof p);
    p.D = &D; p.mode = 0; p.nitem = np;
    p.th = (double *) malloc((4 * (size_t) np + 1) * sizeof(double));
    p.nev = (int *) malloc((np + 1) * sizeof(int));
    if (p.th == NULL || p.nev == NULL) {
        rc = sk_fail(err, SK_ERR_ALLOC, "allele balance model fit: out of memory");
    } else {
        for (int i = 0; i < np; i++) {
            p.th[4 * i] = pr[i]; p.th[4 * i + 1] = log10(pr[i + np]);
            p.th[4 * i + 2] = pr[i + 2 * np]; p.th[4 * i + 3] = log10(pr[i + 3 * np]);
        }
        p.out = logq;
        if (np > 0) rc = pool_run(&p, nthreads, err);
    }
    free(p.th); free(p.nev); free(D.bstart);
    return rc;
}

int sk_ab_fit_gradient(const double *x, const double *y, const double *d, const int *seg, int n,
    int likelihood, int kernel, const double *sc, int ns, int nbest, int nthreads, int maxit,
    double *screen_logq, double *s, double *nev_out, sk_err *err)
{
    AbData D;
    int rc = data_init(&D, x, y, d, seg, n, likelihood, kernel, err);
    if (rc != 0) { free(D.bstart); return rc; }
    if (nbest > ns) nbest = ns;
    if (nbest < 1) { free(D.bstart); return sk_fail(err, SK_ERR_INPUT, "nbest must be at least 1"); }

    Pool p, q;
    memset(&p, 0, sizeof p);
    memset(&q, 0, sizeof q);
    int *order = NULL, *used = NULL;
    p.D = &D; p.mode = 0; p.nitem = ns;
    p.th = (double *) malloc(4 * (size_t) ns * sizeof(double));
    p.nev = (int *) malloc(ns * sizeof(int));
    order = (int *) malloc(ns * sizeof(int));
    used = (int *) calloc(ns, sizeof(int));
    q.th = (double *) malloc(4 * (size_t) nbest * sizeof(double));
    q.out = (double *) malloc(nbest * sizeof(double));
    q.nev = (int *) malloc(nbest * sizeof(int));
    if (!p.th || !p.nev || !order || !used || !q.th || !q.out || !q.nev) {
        rc = sk_fail(err, SK_ERR_ALLOC, "allele balance model fit: out of memory");
        goto done;
    }
    for (int i = 0; i < ns; i++) for (int k = 0; k < 4; k++) p.th[4 * i + k] = sc[i + (size_t) k * ns];
    p.out = screen_logq;
    if ((rc = pool_run(&p, nthreads, err)) != 0) goto done;
    long nev = ns;

    /* the nbest best screen points, in order of log q (NAN last) */
    for (int k = 0; k < nbest; k++) {
        int bi = -1;
        for (int i = 0; i < ns; i++) {
            if (used[i]) continue;
            if (bi < 0 || (!isnan(p.out[i]) && (isnan(p.out[bi]) || p.out[i] > p.out[bi]))) bi = i;
        }
        used[bi] = 1; order[k] = bi;
    }
    q.D = &D; q.mode = 1; q.nitem = nbest; q.maxit = maxit;
    for (int k = 0; k < nbest; k++) for (int j = 0; j < 4; j++) q.th[4 * k + j] = sc[order[k] + (size_t) j * ns];
    if ((rc = pool_run(&q, nthreads, err)) != 0) goto done;

    for (int k = 0; k < nbest; k++) {
        double *th = q.th + 4 * k;
        double a = th[0], lb = th[1], c = th[2], ld = th[3];
        if (lb > ld) { double t = a; a = c; c = t; t = lb; lb = ld; ld = t; }   /* symmetric model: report b <= d */
        s[k] = order[k] + 1; s[k + nbest] = a; s[k + 2 * nbest] = pow(10, lb);
        s[k + 3 * nbest] = c; s[k + 4 * nbest] = pow(10, ld); s[k + 5 * nbest] = q.out[k];
        nev += q.nev[k];
    }
    *nev_out = (double) nev;
done:
    free(p.th); free(p.nev); free(order); free(used); free(q.th); free(q.out); free(q.nev); free(D.bstart);
    return rc;
}

int sk_ab_kalman_predict(const double *x, const double *y, const double *d, const int *seg, int n,
    int kernel, const double *pr, const int *loo, double *out, sk_err *err)
{
    AbData D;
    int rc = data_init(&D, x, y, d, seg, n, LIK_KALMAN, kernel, err);
    if (rc != 0) { free(D.bstart); return rc; }
    const double th[4] = {pr[0], log10(pr[1]), pr[2], log10(pr[3])};
    KW w;
    if (kw_alloc(&w, &D) != 0) { free(D.bstart); return sk_fail(err, SK_ERR_ALLOC, "ab_kalman_predict: out of memory"); }
    omp_one_thread();
    const double v = kw_laplace(&w, D.kernel, th, 1);
    if (isnan(v)) {
        kw_free(&w); free(D.bstart);
        return sk_fail(err, SK_ERR_NUMERIC, "ab_kalman_predict: the Laplace approximation did not converge");
    }
    const KKern k = kkern_of(D.kernel, th);
    kw_pass(&w, &k, w.YT, w.W, w.MEAN, w.VAR);
    double *m = out, *sd = out + D.n;
    for (int i = 0; i < D.n; i++) {
        double mi = w.MEAN[i], vi = w.VAR[i];
        if (loo[i] && w.W[i] > 0) {
            const double lv = 1 / (1 / vi - w.W[i]);
            mi = lv * (mi / vi - w.W[i] * w.YT[i]); vi = lv;
        }
        m[i] = mi; sd[i] = sqrt(vi);
    }
    kw_free(&w);
    free(D.bstart);
    return 0;
}
