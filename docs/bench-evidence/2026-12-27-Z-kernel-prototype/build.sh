cd $1; for cc in g++ clang++; do O=/tmp/k42_$cc; mkdir -p $O; n=0
for t in "sse2 -msse2" "avx -mavx" "avx2 -mavx2 -mfma" "avx512 -mavx512f -mavx512dq -DT512"; do set -- $t; k=$1; shift; $cc -O3 -std=c++20 -ffp-contract=off "$@" "-DNAME(x)=x##_$k" -c k.cpp -o $O/$k.o; echo "$cc $k masked rip loads $(objdump -d $O/$k.o | grep -cE '\(%rip\).*\{%k') masked stores $(objdump -d $O/$k.o | grep -E '(vmaskmov|\),?\{%k|\)\{%k)' | grep -vc rip) branches in loop $(objdump -d $O/$k.o | grep -cE '\sj[a-z]+ ')"; done
$cc -O2 -std=c++20 main.cpp $O/*.o -o $O/m && $O/m; done
