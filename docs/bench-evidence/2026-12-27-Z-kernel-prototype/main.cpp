#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
struct RangeConst{double lo,hi,in,out;}; struct AffineLo{double lo,c0,c1,out;};
#define D(t) extern "C" void range_const_##t(const double*,double*,std::size_t,const RangeConst&); extern "C" void affine_lo_##t(const double*,double*,std::size_t,const AffineLo&);
D(sse2) D(avx) D(avx2) D(avx512)
int main(int c,char**){ constexpr std::size_t N=4096; alignas(64) static double x[N],r[N+512],q[N]; for(auto&v:x) v=4.0*rand()/RAND_MAX-1; x[5]=0.0/ (x[5]-x[5]);
 auto T=[&](const char*n,auto f){ double b=1e9; for(int k=0;k<20000;++k){auto a=std::chrono::steady_clock::now(); f(); b=std::min(b,std::chrono::duration<double>(std::chrono::steady_clock::now()-a).count());} static bool first=true; std::printf("%s %.3f ns/el\n",n,b/N*1e9);};
 RangeConst p{0,2,.5,0}; AffineLo a{0,.5,-1.7,-1e300*1e300};
#define R(t) T("range_const " #t,[&]{range_const_##t(x,r,N,p);}); T("affine_lo  " #t,[&]{affine_lo_##t(x,r,N,a);});
 R(sse2) R(avx) if(c<2){ R(avx2) R(avx512) } }
