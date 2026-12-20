// Probe: where does the throughput reference (tputStepNs) read high on I?
// Measures tputStepNs (median of N samples) after different preceding work, under a ClockPin.
#include "sustained_timing.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace bench_timing;

static std::vector<double> buf(1 << 19, 1.0001);  // 4 MiB
static std::vector<double> out(1 << 19, 0.0);
static volatile double vsink = 0;

static void scalarFp(int n) {  // libm-style scalar work
    double s = 0;
    for (int i = 0; i < n; ++i) s += std::exp(buf[i & 4095] * 1e-3);
    vsink = s;
}
static void stream(std::size_t n) {  // memory traffic
    double s = 0;
    for (std::size_t i = 0; i < n; ++i) s += buf[i];
    vsink = s;
}

__attribute__((target("avx"))) static void avxCopy(std::size_t n) {  // read n, write n
    const __m256d k = _mm256_set1_pd(1.0000001);
    for (std::size_t i = 0; i + 4 <= n; i += 4)
        _mm256_storeu_pd(&out[i], _mm256_mul_pd(_mm256_loadu_pd(&buf[i]), k));
    vsink = out[n / 2];
}
template <class Pre>
static double measure(Pre&& pre, int n = 400) {
    std::vector<double> t, r;
    for (int i = 0; i < n; ++i) {
        pre();
        r.push_back(refStepNs());  // as in the cell: ref first, then tput
        t.push_back(tputStepNs());
        busyGap(1000.0);  // keep spacing similar
    }
    return medianOf(t);
}

int main(int argc, char** argv) {
    unsigned spinners = argc > 1 ? static_cast<unsigned>(std::atoi(argv[1])) : 3;
    enableVectorWarm(true);
    ClockPin pin(spinners);
    pin.hold(spinners > 0);
    const double L = spinners ? pin.tputReferenceNs() : measure([] { busyGap(1000.0); });
    std::printf("spinners %u  pinned latency level %.5f  tput level %.5f\n", spinners,
                pin.referenceNs(), L);
    struct Case { const char* name; double v; };
    std::vector<Case> cs;
    cs.push_back({"after busyGap(1000) [level ctx]", measure([] { busyGap(1000.0); })});
    cs.push_back({"after nothing (back to back)", measure([] {})});
    cs.push_back({"after scalar exp x200 (~2us)", measure([] { scalarFp(200); })});
    cs.push_back({"after scalar exp x5000 (~50us)", measure([] { scalarFp(5000); })});
    cs.push_back({"after AVX warm 100us", measure([] { vectorWarm(100.0); })});
    cs.push_back({"after stream 32KiB", measure([] { stream(4096); })});
    cs.push_back({"after stream 4MiB", measure([] { stream(buf.size()); }, 200)});
    cs.push_back({"after AVX r+w 64K elems (1 MiB)", measure([] { avxCopy(1 << 16); }, 200)});
    cs.push_back({"after AVX r+w 400K elems (6.4 MiB)", measure([] { avxCopy(400000); }, 200)});
    cs.push_back({"after AVX r+w 500K elems (8 MiB)", measure([] { avxCopy(500000); }, 200)});
    cs.push_back({"after busyGap(1000) again", measure([] { busyGap(1000.0); })});
    for (auto& c : cs) std::printf("  %-36s %.5f  %+.3f\n", c.name, c.v, c.v / L - 1);
    // A real spaced cell with a trivial and a scalar-FP call.
    CellBudget b = cellBudgetFromEnv();
    auto c1 = timeCellSpaced([] {}, 2000.0, b);
    auto c2 = timeCellSpaced([] { scalarFp(2000); }, 2000.0, b);
    auto c3 = timeCell([] { scalarFp(2000); }, b);
    std::printf("  timeCellSpaced noop          tput %.5f %+.3f  ref %.5f\n", c1.tput_step_ns,
                c1.tput_step_ns / L - 1, c1.ref_step_ns);
    std::printf("  timeCellSpaced scalar exp    tput %.5f %+.3f  ref %.5f\n", c2.tput_step_ns,
                c2.tput_step_ns / L - 1, c2.ref_step_ns);
    std::printf("  timeCell (back to back)      tput %.5f %+.3f  ref %.5f\n", c3.tput_step_ns,
                c3.tput_step_ns / L - 1, c3.ref_step_ns);
}
