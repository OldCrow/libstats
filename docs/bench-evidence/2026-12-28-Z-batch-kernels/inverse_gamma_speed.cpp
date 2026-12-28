#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
using namespace stats; using P=detail::PerformanceHint::PreferredStrategy;
int main(){ std::mt19937_64 g(7); using C=std::chrono::steady_clock;
 for(double a:{2.5,150.0}){ InverseGammaDistribution d(a,1.3*a/2.5); std::uniform_real_distribution<> u(0.1,3); std::vector<double> x(500000),r(500000); for(auto&v:x) v=u(g);
 for(int op=0;op<2;++op) for(auto [nm,p]:{std::pair{"V",P::FORCE_VECTORIZED},{"P",P::FORCE_PARALLEL},{"A",P::AUTO}}) for(std::size_t n:{4u,16u,64u,1024u,8192u,50000u,500000u}){ if(p==P::FORCE_PARALLEL&&n<1024) continue; detail::PerformanceHint h; h.strategy=p; std::span<const double> in(x.data(),n); std::span<double> o(r.data(),n);
  auto run=[&]{ if(op) d.getLogProbability(in,o,h); else d.getProbability(in,o,h); }; auto t0=C::now(); while(C::now()-t0<std::chrono::milliseconds(60)) run();
  std::vector<double> t; t0=C::now(); while(C::now()-t0<std::chrono::milliseconds(80)||t.size()<5){ int k=n<2048?int(20000/n):1; auto s=C::now(); for(int i=0;i<k;++i) run(); t.push_back(std::chrono::duration<double>(C::now()-s).count()/k/double(n)*1e9);} std::nth_element(t.begin(),t.begin()+t.size()/2,t.end()); std::printf("%g,%s,%s,%zu,%.3f\n",a,op?"L":"P",nm,n,t[t.size()/2]); } } }
