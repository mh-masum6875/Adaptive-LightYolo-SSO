/* Stage-1 gate in C: 44 window statistics + 400-tree gradient boosting, for one 4 x 64 window of 8-bit readings. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include "gb_model.h"

static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static double median(const double *v, int n) {
    double tmp[64]; memcpy(tmp, v, n * sizeof(double)); qsort(tmp, n, sizeof(double), cmpd);
    return (n % 2) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
}

static double stdv(const double *v, int n) {
    double m = 0, q = 0; for (int i = 0; i < n; i++) m += v[i]; m /= n;
    for (int i = 0; i < n; i++) q += (v[i] - m) * (v[i] - m); return sqrt(q / n);
}

void gb_features(const unsigned char *w, double *f) {
    for (int b = 0; b < 4; b++) {
        double s[64], d[63], ad[63], res[64], ws[57];
        double mn = 1e9, mx = -1e9, mean = 0, maxad = 0, st = 0, tt = 0;
        for (int i = 0; i < 64; i++) { s[i] = w[b * 64 + i]; mean += s[i]; if (s[i] < mn) mn = s[i]; if (s[i] > mx) mx = s[i]; }
        mean /= 64;
        for (int i = 0; i < 63; i++) { d[i] = s[i + 1] - s[i]; ad[i] = fabs(d[i]); if (ad[i] > maxad) maxad = ad[i]; }
        double med = median(s, 64), maxdev = 0;
        for (int i = 0; i < 64; i++) { double e = fabs(s[i] - med); if (e > maxdev) maxdev = e; }
        for (int i = 0; i < 64; i++) { double t = i - 31.5; st += s[i] * t; tt += t * t; }
        double slope = st / tt;
        for (int i = 0; i < 64; i++) res[i] = s[i] - mean - slope * (i - 31.5);
        double run = 0, cur = 0;
        for (int i = 0; i < 63; i++) { cur = (d[i] == 0) ? cur + 1 : 0; if (cur > run) run = cur; }
        double wmax = 0; for (int i = 0; i < 57; i++) { ws[i] = stdv(s + i, 8); if (ws[i] > wmax) wmax = ws[i]; }
        double wmed = median(ws, 57), admed = median(ad, 63);
        double *o = f + b * 11;
        o[0] = stdv(s, 64); o[1] = mx - mn; o[2] = maxad; o[3] = maxdev; o[4] = slope; o[5] = stdv(res, 64); o[6] = run;
        o[7] = wmax; o[8] = wmed; o[9] = wmax / (wmed + 0.5); o[10] = maxad / (admed + 0.5);
    }
}

double gb_predict(const double *f) {
    double r = BASE;
    for (int t = 0; t < NT; t++) {
        int n = ROOT[t];
        while (!LF[n]) n = (f[FI[n]] <= TH[n]) ? LE[n] : RI[n];
        r += VA[n];
    }
    return 1.0 / (1.0 + exp(-r));
}

/* score of one window (4 x 64 readings, band-major, 8-bit): used from Python through ctypes */
double gb_score(const unsigned char *w) { double f[44]; gb_features(w, f); return gb_predict(f); }

#ifndef GB_LIB
int main(void) {
    enum { N = 1470 };
    static unsigned char W[N * 256]; static double P[N];
    FILE *fw = fopen("test_windows.u8", "rb"), *fp = fopen("test_probs.f64", "rb");
    if (fread(W, 1, sizeof W, fw) != sizeof W || fread(P, sizeof(double), N, fp) != N) { fprintf(stderr, "read error\n"); return 1; }
    double maxerr = 0, f[44];
    for (int i = 0; i < N; i++) { gb_features(W + i * 256, f); double p = gb_predict(f); if (fabs(p - P[i]) > maxerr) maxerr = fabs(p - P[i]); }
    printf("max |C - scikit-learn| probability difference over %d test windows: %.3g\n", N, maxerr);
    int reps = 20; struct timespec a, b; volatile double sink = 0;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int r = 0; r < reps; r++) for (int i = 0; i < N; i++) { gb_features(W + i * 256, f); sink += gb_predict(f); }
    clock_gettime(CLOCK_MONOTONIC, &b);
    double us = ((b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec)) / 1e3 / (reps * N);
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int r = 0; r < reps; r++) for (int i = 0; i < N; i++) gb_features(W + i * 256, f);
    clock_gettime(CLOCK_MONOTONIC, &b);
    double usf = ((b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec)) / 1e3 / (reps * N);
    printf("per window: %.1f us in total, of which %.1f us for the features (single thread)\n", us, usf);
    return 0;
}
#endif
