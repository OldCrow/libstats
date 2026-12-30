// The NEON loop of constantKernel as shipped, and variants. Same bits required.
#include <arm_neon.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <pthread.h>
#include <random>
#include <vector>
#include <algorithm>
#define NI __attribute__((noinline))
using R = float64x2_t; using M = uint64x2_t; using F = void (*)(const double*, double*, size_t, double, double, double, double);
static inline M nan_(R v) { return vceqzq_u64(vceqq_f64(v, v)); }
NI void shipped(const double* x, double* r, size_t n, double in, double lo, double hi, double out) {
    for (size_t i = 0; i + 2 <= n; i += 2) { R v = vld1q_f64(x + i);
        M o = vorrq_u64(vcltq_f64(v, vdupq_n_f64(lo)), vcltq_f64(vdupq_n_f64(hi), v));
        vst1q_f64(r + i, vbslq_f64(nan_(v), v, vbslq_f64(o, vdupq_n_f64(out), vdupq_n_f64(in)))); } }
NI void two_selects(const double* x, double* r, size_t n, double in, double lo, double hi, double out) {
    for (size_t i = 0; i + 2 <= n; i += 2) { R v = vld1q_f64(x + i);
        R q = vbslq_f64(vcltq_f64(v, vdupq_n_f64(lo)), vdupq_n_f64(out), vdupq_n_f64(in));
        q = vbslq_f64(vcltq_f64(vdupq_n_f64(hi), v), vdupq_n_f64(out), q);
        vst1q_f64(r + i, vbslq_f64(nan_(v), v, q)); } }
NI void kept_or(const double* x, double* r, size_t n, double in, double lo, double hi, double out) {
    for (size_t i = 0; i + 2 <= n; i += 2) { R v = vld1q_f64(x + i);
        M o = vorrq_u64(vcltq_f64(v, vdupq_n_f64(lo)), vcltq_f64(vdupq_n_f64(hi), v));
        __asm__("" : "+w"(o));
        vst1q_f64(r + i, vbslq_f64(nan_(v), v, vbslq_f64(o, vdupq_n_f64(out), vdupq_n_f64(in)))); } }
NI void shipped_unrolled4(const double* x, double* r, size_t n, double in, double lo, double hi, double out) {
    for (size_t i = 0; i + 8 <= n; i += 8) for (size_t k = 0; k < 8; k += 2) { R v = vld1q_f64(x + i + k);
        M o = vorrq_u64(vcltq_f64(v, vdupq_n_f64(lo)), vcltq_f64(vdupq_n_f64(hi), v));
        vst1q_f64(r + i + k, vbslq_f64(nan_(v), v, vbslq_f64(o, vdupq_n_f64(out), vdupq_n_f64(in)))); } }
int main() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const F f[] = {shipped, two_selects, kept_or, shipped_unrolled4};
    const char* name[] = {"shipped", "two_selects", "kept_or", "shipped_unrolled4"};
    const size_t n = 16384; std::vector<double> x(n), r(n), ref(n);
    std::mt19937_64 g(1); std::uniform_real_distribution<double> u(0.0, 3.5);
    for (auto& v : x) v = u(g);
    auto y = x; const double inf = std::numeric_limits<double>::infinity();
    const double sp[] = {NAN, -NAN, inf, -inf, 0.4, 3.1, std::nextafter(0.4, 0), std::nextafter(3.1, 4), 0.0, -0.0};
    for (size_t i = 0; i < 1000; ++i) y[i * 3] = sp[i % 10];
    shipped(y.data(), ref.data(), n, 1 / 2.7, 0.4, 3.1, 0.0);
    std::vector<double> t[4];
    for (int k = 0; k < 61; ++k) for (int j = 0; j < 4; ++j) { int v = (j + k) % 4;
        auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < 1500; ++i) f[v](x.data(), r.data(), n, 1 / 2.7, 0.4, 3.1, 0.0);
        auto b = std::chrono::steady_clock::now();
        t[v].push_back(std::chrono::duration<double, std::nano>(b - a).count() / 1500 / double(n)); }
    for (auto& v : t) std::sort(v.begin(), v.end());
    for (int v = 0; v < 4; ++v) { f[v](y.data(), r.data(), n, 1 / 2.7, 0.4, 3.1, 0.0);
        std::printf("%-18s %.4f ns  ratio to shipped %.3f  quartiles %.4f-%.4f  same bits: %s\n", name[v], t[v][30], t[v][30] / t[0][30], t[v][15], t[v][45],
                    std::memcmp(r.data(), ref.data(), n * 8) ? "NO" : "yes"); } }
