// The bare loops of the placement probes (P1, P3), compiled once per SIMD tier.
// probe_loops.cpp is built several times with different instruction-set flags; each build defines
// one Loops table. placement_probe.cpp calls the tables the CPU supports.
#pragma once

#include <cstddef>

namespace probe {

/// Edges of the fix-up loops: 0 below `lo`, 1 above `hi`, (v - lo) / (hi - lo) between.
struct Edges {
    double lo;
    double hi;
};

struct Loops {
    const char* tier;
    // P1: out[i] = in[i] + 1, three ways to walk the span. n is a multiple of 512.
    void (*forward)(const double* in, double* out, std::size_t n);
    void (*backward)(const double* in, double* out, std::size_t n);  // blocks of 8, last first
    void (*buffered)(const double* in, double* out, std::size_t n);  // through a stack block
    // P3 and #361: the Uniform CDF shape, four ways to settle the edges.
    void (*interior)(const double* v, double* r, std::size_t n, const Edges& e);  // no edges
    void (*conditional)(const double* v, double* r, std::size_t n, const Edges& e);
    void (*guarded)(const double* v, double* r, std::size_t n, const Edges& e);
    void (*one_pass)(const double* v, double* r, std::size_t n, const Edges& e);
};

extern const Loops loops_base;  // the flags libstats' own files get in this build
extern const Loops loops_avx;
extern const Loops loops_avx2;
extern const Loops loops_avx512;

}  // namespace probe
