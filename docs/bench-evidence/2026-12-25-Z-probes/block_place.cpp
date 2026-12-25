// The whole buffered walk with the block placed as the probe does, or clear of both buffers; copy-in by
// memcpy or a vector loop; input 16 bytes off a line. clang-cl /O2 /arch:AVX512. See README.md.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <new>
#include <algorithm>
#include <initializer_list>
using clk = std::chrono::steady_clock;
constexpr std::size_t P = 4096, N = 1024, C = 512;
__declspec(noinline) void viaMemcpy(const double* in, double* b) { std::memcpy(b, in, C * 8); }
__declspec(noinline) void viaLoop(const double* __restrict in, double* __restrict b) {
#pragma clang loop vectorize(enable) distribute(disable)
    for (std::size_t i = 0; i < C; ++i) { b[i] = in[i] + 1.0; }
}
__declspec(noinline) void outStep(const double* __restrict b, double* __restrict o) {
    for (std::size_t i = 0; i < C; ++i) o[i] = b[i] + 1.0;
}
int main() {
    auto* m = static_cast<char*>(::operator new(200 * P, std::align_val_t{65536}));
    std::memset(m, 0, 200 * P);
    auto D = [&](std::size_t o) { return reinterpret_cast<double*>(m + o); };
    auto time = [&](auto f) { double best = 1e18; for (int k = 0; k < 15; ++k) { auto t = clk::now(); for (int q = 0; q < 200; ++q) f();
        best = std::min(best, std::chrono::duration<double, std::nano>(clk::now() - t).count() / 200 / N); } return best; };

    // the whole walk; block and output keep the probe's relation: output = block + 2048 (mod 4096)
    for (int way = 0; way < 2; ++way) for (int fix = 0; fix < 2; ++fix) {
        std::printf("%s, %s:", way ? "loop" : "memcpy", fix ? "block clear of both" : "block 2048 from output");
        for (std::size_t off : {1040, 2064, 2112, 2128, 2160, 2192, 2320}) {   // output past input
            std::size_t bo = (off + 2048) % P;
            if (fix) { double bestd = -1; for (std::size_t c = 0; c < P; c += 64) { auto dist = [](std::size_t a) { a %= P; return double(std::min(a, P - a)); };
                double m2 = std::min(dist(c), dist(off + P - c)); if (m2 > bestd) { bestd = m2; bo = c; } } }
            double lo = 1e18, hi = 0, v[64]; int slow = 0; double* o_ = D(4 * P + off);
            for (std::size_t d = 0; d < 64; ++d) { double* b = D((16 + d) * P + bo);
                v[d] = time([&] { for (std::size_t o = 0; o < N; o += C) { way ? viaLoop(D(16) + o, b) : viaMemcpy(D(16) + o, b); outStep(b, o_ + o); } });
                lo = std::min(lo, v[d]); hi = std::max(hi, v[d]); }
            for (double x : v) slow += x > 1.3 * lo;
            std::printf("  %zu: %.3f x%.2f %d/64", off, lo, hi / lo, slow);
        }
        std::puts("");
    }
}
