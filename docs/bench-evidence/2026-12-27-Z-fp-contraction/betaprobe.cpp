#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"
#include <bit>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>
using namespace stats;
int main(){ std::uint64_t s=88172645463325252ull; auto U=[&]{s^=s<<13;s^=s>>7;s^=s<<17;return double(s>>11)*0x1p-53;};
 const double A[]={0.3,0.5,1,1.5,2,2.3,3,5,8,19,20,25,50.5,120.5,1000,1e5,1e9};
 const double inf=std::numeric_limits<double>::infinity(), sp[]={0.0,-0.0,1.0,-1.0,2.0,-0.5,1.5,5e-324,1e-310,2.3e-308,1e-300,1e-17,1-0x1p-53,1-0x1p-52,inf,-inf,std::numeric_limits<double>::quiet_NaN()};
 for(double a:A) for(double b:A){ BetaDistribution d(a,b); double m=a/(a+b), sd=std::sqrt(d.getVariance());
  auto out=[&](double x){ std::printf("%a,%a,%a,%016llx,%016llx,%016llx\n",a,b,x,(unsigned long long)std::bit_cast<std::uint64_t>(d.getProbability(x)),(unsigned long long)std::bit_cast<std::uint64_t>(d.getLogProbability(x)),(unsigned long long)std::bit_cast<std::uint64_t>(d.getCumulativeProbability(x)));};
  for(double x:sp) out(x); for(int i=0;i<1200;++i) out(i%2?U():m+sd*8*(U()-0.5)); } }
