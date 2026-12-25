// Which page spacings of input and output are slow, in one huge page (argument 1) or in scattered
// 4 KiB pages (0). Linux: gcc -O3 -march=native -include unistd.h huge_pages.c. See README.md.
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
__attribute__((noinline)) void fwd(const double* restrict in, double* restrict out, size_t n) {
    for (size_t i = 0; i < n; ++i)
        out[i] = in[i] + 1.0;
}
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}
int main(int c, char** v) {
    size_t M = 2u << 20;
    int huge = atoi(v[1]);
    char* r = mmap(0, 3 * M, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    char* b = (char*)(((uintptr_t)r + M - 1) & ~(M - 1));
    madvise(b, M, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    if (!huge) {
        unsigned s = getpid(); /* touch in random order so that neighbours are not contiguous */
        srand(s);
        for (int i = 0; i < 20000; ++i)
            b[(rand() % 512) * 4096] = 1;
    }
    memset(b, 0, M);
    long kb = 0;
    char l[200];
    FILE* f = fopen("/proc/self/smaps_rollup", "r");
    while (f && fgets(l, 200, f))
        sscanf(l, "AnonHugePages: %ld", &kb);
    printf("%s AnonHuge %ld KB: slow spacings:", huge ? "huge " : "small", kb);
    for (size_t ip = 0; ip < 4; ip += 3)
        for (size_t d = 2; d < 100; ++d) {
            double best = 1e18;
            for (int k = 0; k < 15; ++k) {
                double t = now();
                for (int q = 0; q < 200; ++q) {
                    fwd((double*)(b + ip * 4096), (double*)(b + (ip + d) * 4096 + 64), 1024);
                    __asm__ volatile("" ::: "memory");
                }
                t = (now() - t) / 200 / 1024;
                if (t < best)
                    best = t;
            }
            if (best > 0.11)
                printf(" %zu", d);
        }
    if (1)
        puts("");
}
