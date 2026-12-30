#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"
#include <bit>
#include <cstdio>
#include <random>
#include <vector>
using namespace stats; using P=detail::PerformanceHint::PreferredStrategy;
int main(){ std::mt19937_64 g(7); std::uniform_real_distribution<double> u(-1,1);
 const double nus[]={1e-300,1e-10,0.9e-8,1e-8,1.1e-8,1e-3,0.5,1,2.5,5,30.9,31,31.1,1e6};
 const double mags[]={1,40,1e8,1e140,9.99e149,1e150,1.1e150,1e154,1e155,1e308};
 for(double nu:nus){auto d=StudentTDistribution::create(nu).unwrap();
  for(double m:mags) for(std::size_t n:{1,2,3,5,8,17,64,1024,1031,40000}) for(int kind=0;kind<4;++kind){
   std::vector<double> x(n),r(n); for(auto&v:x)v=(kind==0?m:4.0)*u(g);
   if(kind==1)x[n/2]=m; if(kind==2)x[n-1]=-m; if(kind==3)x[0]=(n&1)?NAN:INFINITY;
   for(P s:{P::FORCE_SCALAR,P::FORCE_VECTORIZED,P::FORCE_PARALLEL}) for(int op=0;op<2;++op){
    detail::PerformanceHint h{s,std::nullopt}; std::span<const double> a(x); std::span<double> b(r);
    op?d.getLogProbability(a,b,h):d.getProbability(a,b,h);
    unsigned long long k=1469598103934665603ull; for(double v:r)k=(k^std::bit_cast<unsigned long long>(v))*1099511628211ull;
    std::printf("%g %g %zu %d %d %d %llx\n",nu,m,n,kind,(int)s,op,k);}}}}
