/*
 * One Kalman pass of the allele balance model for a fixed state size PN per Matern component (PN = nu + 1/2;
 * ab_fit.c includes this file for PN = 1, 2, 3 so that the small matrix loops have constant bounds).
 *
 * The latent AB f is the sum of two independent Matern processes, each a linear SDE whose state is f's
 * component and its first PN - 1 derivatives, scaled by lambda^k (lambda = sqrt(2 nu) / length) so that the
 * stationary covariance Pn and the transitions are dimensionless:
 *   transition over a gap D: A = exp(-t) (I + N t + N^2 t^2 / 2), t = lambda D;  noise Q = s (Pn - A Pn A').
 * Observations are Laplace pseudo-observations ytilde_i = f_i + g_i / W_i with noise variance 1 / W_i.
 *
 * Forward: Kalman filter, the block-diagonal transition applied block by block.
 * Backward: modified Bryson-Frazier smoother (no matrix inverse):
 *   lambda^_k = H' e_k + (I - K_k H)' lambda~_k,  lambda~_{k-1} = A_k' lambda^_k,  E f_k = H zp_k + (Pp_k H')' lambda^_k
 *   Lambda^_k = H' H / S_k + (I - K_k H)' Lambda~_k (I - K_k H),  Lambda~_{k-1} = A_k' Lambda^_k A_k,
 *   var f_k = H Pp_k H' - (Pp_k H')' Lambda^_k (Pp_k H')
 * with e_k = innovation / S_k, K_k = Pp_k H' / S_k. Only H zp, Pp H', S and e are stored per row.
 * Transitions depend only on each component's lambda, so they are cached per component (Newton steps and
 * changes of the amplitudes reuse them).
 */
#define MN (2 * PN)
#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#define FN(name) CAT(name, PN)

static void FN(kw_trans_)(KW *w, const KKern *k)
{
    double Pn[PN * PN], N[PN * PN], N2[PN * PN];
    kw_comp_mats(PN, Pn, N);
    for (int i = 0; i < PN; i++)
        for (int j = 0; j < PN; j++) { double s = 0; for (int l = 0; l < PN; l++) s += N[i * PN + l] * N[l * PN + j]; N2[i * PN + j] = s; }
    for (int c = 0; c < 2; c++) {
        if (w->clam[c] == k->lam[c]) continue;
        for (int i = 1; i < w->n; i++) {
            if (w->seg[i]) continue;
            const double t = k->lam[c] * (w->X[i] - w->X[i - 1]), e = exp(-t);
            double *Ac = w->cA[c] + (size_t) i * PN * PN, *Qc = w->cQ[c] + (size_t) i * PN * PN, tmp[PN * PN];
            for (int r = 0; r < PN; r++)
                for (int j = 0; j < PN; j++)
                    Ac[r * PN + j] = e * ((r == j) + N[r * PN + j] * t + N2[r * PN + j] * t * t / 2);
            for (int r = 0; r < PN; r++)
                for (int j = 0; j < PN; j++) { double s = 0; for (int l = 0; l < PN; l++) s += Ac[r * PN + l] * Pn[l * PN + j]; tmp[r * PN + j] = s; }
            for (int r = 0; r < PN; r++)
                for (int j = 0; j < PN; j++) { double s = 0; for (int l = 0; l < PN; l++) s += tmp[r * PN + l] * Ac[j * PN + l]; Qc[r * PN + j] = Pn[r * PN + j] - s; }
        }
        w->clam[c] = k->lam[c];
    }
}

static double FN(kw_pass_)(KW *w, const KKern *k, const double *yt, const double *wt, double *mean, double *var)
{
    FN(kw_trans_)(w, k);
    double Pn[PN * PN], N[PN * PN];
    kw_comp_mats(PN, Pn, N);
    const double s[2] = {k->s[0], k->s[1]};
    double xq[MN], Pq[MN * MN];
    double ll = 0;
    const int n = w->n;
    for (int i = 0; i < n; i++) {
        double xp[MN], Pp[MN * MN];
        if (w->seg[i]) {
            memset(xp, 0, sizeof xp); memset(Pp, 0, sizeof Pp);
            for (int c = 0; c < 2; c++)
                for (int r = 0; r < PN; r++)
                    for (int j = 0; j < PN; j++) Pp[(c * PN + r) * MN + c * PN + j] = s[c] * Pn[r * PN + j];
        } else {
            const double *A[2] = {w->cA[0] + (size_t) i * PN * PN, w->cA[1] + (size_t) i * PN * PN};
            const double *Q[2] = {w->cQ[0] + (size_t) i * PN * PN, w->cQ[1] + (size_t) i * PN * PN};
            double T[MN * MN];
            for (int c = 0; c < 2; c++)
                for (int r = 0; r < PN; r++) {
                    double sx = 0;
                    for (int l = 0; l < PN; l++) sx += A[c][r * PN + l] * xq[c * PN + l];
                    xp[c * PN + r] = sx;
                    for (int j = 0; j < MN; j++) {
                        double st = 0;
                        for (int l = 0; l < PN; l++) st += A[c][r * PN + l] * Pq[(c * PN + l) * MN + j];
                        T[(c * PN + r) * MN + j] = st;
                    }
                }
            for (int r = 0; r < MN; r++)
                for (int d = 0; d < 2; d++)
                    for (int j = 0; j < PN; j++) {
                        double sp = 0;
                        for (int l = 0; l < PN; l++) sp += T[r * MN + d * PN + l] * A[d][j * PN + l];
                        Pp[r * MN + d * PN + j] = sp;
                    }
            for (int d = 0; d < 2; d++)
                for (int r = 0; r < PN; r++)
                    for (int j = 0; j < PN; j++) Pp[(d * PN + r) * MN + d * PN + j] += s[d] * Q[d][r * PN + j];
        }
        double *PH = w->PH + (size_t) i * MN;
        for (int r = 0; r < MN; r++) PH[r] = Pp[r * MN] + Pp[r * MN + PN];
        const double hx = xp[0] + xp[PN], hph = PH[0] + PH[PN];
        w->HX[i] = hx; w->HPH[i] = hph;
        if (wt[i] > 0) {
            const double S = hph + 1.0 / wt[i], v = yt[i] - hx, e = v / S;
            for (int r = 0; r < MN; r++) xq[r] = xp[r] + PH[r] * e;
            for (int r = 0; r < MN; r++)
                for (int c = 0; c < MN; c++) Pq[r * MN + c] = Pp[r * MN + c] - PH[r] * PH[c] / S;
            ll += -0.5 * (log(2 * M_PI * S) + v * e);
            w->SI[i] = 1 / S; w->E[i] = e;
        } else {
            memcpy(xq, xp, sizeof xq); memcpy(Pq, Pp, sizeof Pq);
            w->SI[i] = 0; w->E[i] = 0;
        }
    }
    if (!mean) return ll;

    double lh[MN] = {0}, Lh[MN * MN] = {0};      /* lambda^, Lambda^ of row i + 1 */
    for (int i = n - 1; i >= 0; i--) {
        double lt[MN], Lt[MN * MN];
        if (i == n - 1 || w->seg[i + 1]) {
            memset(lt, 0, sizeof lt);
            if (var) memset(Lt, 0, sizeof Lt);
        } else {
            const double *A[2] = {w->cA[0] + (size_t) (i + 1) * PN * PN, w->cA[1] + (size_t) (i + 1) * PN * PN};
            for (int c = 0; c < 2; c++)
                for (int r = 0; r < PN; r++) {
                    double sl = 0;
                    for (int l = 0; l < PN; l++) sl += A[c][l * PN + r] * lh[c * PN + l];
                    lt[c * PN + r] = sl;
                }
            if (var) {
                double U[MN * MN];                   /* A' Lambda^ */
                for (int c = 0; c < 2; c++)
                    for (int r = 0; r < PN; r++)
                        for (int j = 0; j < MN; j++) {
                            double su = 0;
                            for (int l = 0; l < PN; l++) su += A[c][l * PN + r] * Lh[(c * PN + l) * MN + j];
                            U[(c * PN + r) * MN + j] = su;
                        }
                for (int r = 0; r < MN; r++)
                    for (int d = 0; d < 2; d++)
                        for (int j = 0; j < PN; j++) {
                            double sv = 0;
                            for (int l = 0; l < PN; l++) sv += U[r * MN + d * PN + l] * A[d][l * PN + j];
                            Lt[r * MN + d * PN + j] = sv;
                        }
            }
        }
        const double *PH = w->PH + (size_t) i * MN;
        memcpy(lh, lt, sizeof lh);
        if (var) memcpy(Lh, Lt, sizeof Lh);
        if (w->SI[i] > 0) {
            const double si = w->SI[i];
            double kl = 0;
            for (int r = 0; r < MN; r++) kl += PH[r] * si * lt[r];
            lh[0] += w->E[i] - kl; lh[PN] += w->E[i] - kl;
            if (var) {
                double u[MN], kap = 0;               /* u = Lambda~ K, kap = K' Lambda~ K */
                for (int r = 0; r < MN; r++) { double su = 0; for (int l = 0; l < MN; l++) su += Lt[r * MN + l] * PH[l] * si; u[r] = su; }
                for (int r = 0; r < MN; r++) kap += PH[r] * si * u[r];
                for (int j = 0; j < MN; j++) {
                    Lh[0 * MN + j] -= u[j]; Lh[PN * MN + j] -= u[j];
                    Lh[j * MN + 0] -= u[j]; Lh[j * MN + PN] -= u[j];
                }
                const double add = kap + si;
                Lh[0] += add; Lh[PN] += add; Lh[PN * MN] += add; Lh[PN * MN + PN] += add;
            }
        }
        double m = w->HX[i];
        for (int r = 0; r < MN; r++) m += PH[r] * lh[r];
        mean[i] = m;
        if (var) {
            double q = 0;
            for (int r = 0; r < MN; r++) { double sq = 0; for (int l = 0; l < MN; l++) sq += Lh[r * MN + l] * PH[l]; q += PH[r] * sq; }
            var[i] = w->HPH[i] - q;
        }
    }
    return ll;
}

#undef MN
#undef FN
