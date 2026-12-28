# Does test_batch_kernels fail on a broken wrapper or kernel? One mutation at a time, AVX-512, GCC.
R=~/k42/new; W=~/k42/mut; mkdir -p $W; cd $W; G=$(find ~/k42 /usr/lib -name 'libgtest.a' 2>/dev/null | head -1); GM=$(find ~/k42 /usr/lib -name 'libgtest_main.a' | head -1); GI=$(find ~/k42 -path '*gtest-src/googletest/include' | head -1)
T="-std=c++20 -O2 -ffp-contract=off -I$R/src ${GI:+-I$GI}"
printf '#include "batch_kernels.h"\nnamespace stats::detail{extern const BatchKernels kT; const BatchKernels& batchKernels() noexcept{return kT;}}\n' > sel.cpp
printf '#define LIBSTATS_BATCH_KERNELS_SCALAR\n#define LIBSTATS_BATCH_KERNELS_TABLE kBatchKernelsFallback\n#include "batch_kernels.inc"\n' > fb.cpp
grep -B6 "define LIBSTATS_BATCH_KERNELS_TABLE" $R/src/simd_fallback.cpp | grep define | head -2
g++ $T -c $R/tests/test_batch_kernels.cpp -o t.o & g++ $T -c sel.cpp & g++ $T -c fb.cpp & wait
m(){ local n=$1; mkdir -p m$n; cp $R/src/batch_kernels.h m$n/; python3 - "$R/src/batch_kernels.inc" m$n/batch_kernels.inc "$2" "$3" <<'P'
import sys; s=open(sys.argv[1]).read(); assert s.count(sys.argv[3])>=1,sys.argv[3]; i=s.rindex(sys.argv[3]); open(sys.argv[2],'w').write(s[:i]+sys.argv[4]+s[i+len(sys.argv[3]):])
P
printf '#include <immintrin.h>\n#define LIBSTATS_BATCH_KERNELS_AVX512\n#define LIBSTATS_BATCH_KERNELS_FMA\n#define LIBSTATS_BATCH_KERNELS_TABLE kT\n#include "batch_kernels.inc"\n' > m$n/a.cpp
g++ -Im$n $T -mavx512f -mavx512dq -mavx512vl -mavx512bw -mfma -c m$n/a.cpp -o m$n/a.o && g++ t.o sel.o fb.o m$n/a.o $GM $G -pthread -o m$n/t && ./m$n/t > m$n/out; echo "$n: $2 => $3: exit $? $(grep -c '^\[  FAILED  \].*ms' m$n/out) failed"; }
m 0 "_mm512_mask_blend_pd(m, no, yes)" "_mm512_mask_blend_pd(m, no, yes)" &
m 1 "_mm512_mask_blend_pd(m, no, yes)" "_mm512_mask_blend_pd(m, yes, no)" &
m 2 "_mm512_cmp_pd_mask(a, b, _CMP_LT_OQ)" "_mm512_cmp_pd_mask(a, b, _CMP_LE_OQ)" & wait
m 3 "return m == 0xFF;" "return m != 0;" &
m 4 "_mm512_fnmadd_pd(a, b, c)" "_mm512_fmadd_pd(a, b, c)" &
m 5 "V::fms(V::set(beta), v, y)" "V::fms(V::set(beta), v, v)" & wait
