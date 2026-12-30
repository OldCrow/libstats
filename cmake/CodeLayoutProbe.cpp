// Compiled by cmake/CodeLayout.cmake, with and without each layout option, to see whether the
// option changes the object. Never linked. It needs jumps enough that some meet a 32-byte
// boundary, and loops, and must include nothing.

#define STEP(k)                                                                                    \
    if (x[i] > (k))                                                                                \
        s += x[i] * ((k) + 3);                                                                     \
    else if (x[i] < -(k))                                                                          \
        s ^= opaque(s);                                                                            \
    if (s == (k) * 7)                                                                              \
        return s;

long opaque(long);

long branches(const long* x, long n) {
    long s = 0;
    for (long i = 0; i < n; ++i) {
        STEP(1) STEP(2) STEP(3) STEP(5) STEP(7) STEP(11) STEP(13) STEP(17) STEP(19) STEP(23)
    }
    for (long i = 0; i < n; ++i)
        s += opaque(x[i]);
    for (long i = 0; i < n; ++i)
        s ^= opaque(x[i] + s);
    return s;
}
