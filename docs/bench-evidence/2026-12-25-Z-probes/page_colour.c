// Does the cost of a cheap kernel over L2-sized buffers depend on which physical pages it got?
// Twelve input/output/decoy sets, five timings each, in scattered 4 KiB pages (0) or 2 MiB huge
// pages (1). Between calls the caller fills the decoy, as P7 does. See README.md.
// Linux: gcc -O3 -march=native page_colour.c
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
enum { SETS = 12, ROUNDS = 5, CALLS = 301 };
#define M ((size_t)2 << 20)
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}
static int cmp(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}
__attribute__((noinline)) void kernel(const double* restrict in, double* restrict out, size_t n) {
    for (size_t i = 0; i < n; ++i)
        out[i] = in[i] >= 0.2 && in[i] <= 0.9 ? 1.5 : 0.0;
}
int main(int c, char** v) {
    int huge = c > 1 && atoi(v[1]);
    size_t n = c > 2 ? (size_t)atoi(v[2]) : 51200, span = (n * 8 + 4095) / 4096 * 4096;
    size_t each = (3 * span + 4 * 4096 + M - 1) / M * M, all = SETS * each;
    char* r = mmap(0, all + M, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    char* b = (char*)(((uintptr_t)r + M - 1) & ~(M - 1));
    madvise(b, all, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    srand((unsigned)getpid());
    if (!huge)
        for (size_t i = 0; i < all / 4096 * 12; ++i)
            b[((size_t)rand() * 32768u + (size_t)rand()) % (all / 4096) * 4096] = 1;
    memset(b, 0, all);
    double* fresh = malloc(n * 8);
    for (size_t i = 0; i < n; ++i)
        fresh[i] = rand() / (double)RAND_MAX;
    double med[SETS][ROUNDS], t[CALLS];
    for (int s = 0; s < SETS; ++s)
        memcpy(b + s * each, fresh, n * 8);
    for (int k = 0; k < ROUNDS; ++k)
        for (int s = 0; s < SETS; ++s) {
            char* in = b + s * each;
            double* out = (double*)(in + span + 4096 + 2048);
            double* decoy = (double*)(in + 2 * span + 3 * 4096);
            for (int q = 0; q < CALLS; ++q) {
                memcpy(decoy, fresh, n * 8);
                double a = now();
                kernel((double*)in, out, n);
                t[q] = (now() - a) / n;
            }
            qsort(t, CALLS, 8, cmp);
            med[s][k] = t[CALLS / 2];
        }
    double lo = 1e9, hi = 0;
    printf("%s n %zu:", huge ? "huge " : "small", n);
    for (int s = 0; s < SETS; ++s) {
        qsort(med[s], ROUNDS, 8, cmp);
        double m = med[s][ROUNDS / 2];
        lo = m < lo ? m : lo;
        hi = m > hi ? m : hi;
        printf(" %.3f(%.0f%%)", m, 100 * (med[s][ROUNDS - 1] / med[s][0] - 1));
    }
    printf("  max/min %.2f\n", hi / lo);
}
