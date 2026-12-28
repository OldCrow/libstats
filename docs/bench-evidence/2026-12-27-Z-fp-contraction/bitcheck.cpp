// Prints one hash per (distribution, op, strategy, size): do two builds return the same bits?
// Inputs are fixed literals ranges, not quantiles, so both builds see the same doubles.
#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"
#include <bit>
#include <cstdint>
#include <cstdio>
#include <span>
#include <limits>
#include <vector>
using namespace stats;
using H = detail::PerformanceHint; using P = H::PreferredStrategy;
static std::uint64_t mix(std::uint64_t h, double v){ if (v!=v) v=std::numeric_limits<double>::quiet_NaN(); h^=std::bit_cast<std::uint64_t>(v); h*=1099511628211ull; return h^(h>>29); }
static bool dump=false;
template<class D> void run(const char* n, const D& d, double lo, double hi, bool integer=false){
  static const std::size_t sizes[]={1,3,7,8,64,255,256,257,513,1024,4099,20000};
  std::uint64_t s=88172645463325252ull;
  std::vector<double> x(20000), p(20000), r(20000);
  for(std::size_t i=0;i<x.size();++i){ s^=s<<13; s^=s>>7; s^=s<<17; double u=double(s>>11)*0x1p-53; x[i]=lo+(hi-lo)*u; if(integer) x[i]=double((long long)x[i]); p[i]=u; }
  struct S{const char*n;P p;}; const S st[]={{"S",P::FORCE_SCALAR},{"V",P::FORCE_VECTORIZED},{"P",P::FORCE_PARALLEL}};
  for(int op=0;op<3;++op) for(auto& q:st) for(auto m:sizes){
    H h; h.strategy=q.p; std::span<const double> in(x.data(),m); std::span<double> out(r.data(),m);
    if(op==0) d.getProbability(in,out,h); else if(op==1) d.getLogProbability(in,out,h); else d.getCumulativeProbability(in,out,h);
    std::uint64_t k=14695981039346656037ull; for(auto v:out) k=mix(k,v);
    std::printf("%s,%d,%s,%zu,%016llx\n",n,op,q.n,m,(unsigned long long)k);
    if(dump&&m==20000) for(std::size_t i=0;i<m;++i) std::printf("#%s,%d,%s,%zu,%a,%a\n",n,op,q.n,i,in[i],out[i]);
  }
  std::uint64_t k=1; for(int i=0;i<4000;++i) k=mix(k,d.getQuantile(p[i])); std::printf("%s,q,s,4000,%016llx\n",n,(unsigned long long)k);
  k=1; for(int i=0;i<4000;++i){k=mix(k,d.getSurvival(x[i]));} std::printf("%s,sf,s,4000,%016llx\n",n,(unsigned long long)k);
  D f=d; std::vector<double> data(p.size()); for(std::size_t i=0;i<4000;++i) data[i]=x[i]; data.resize(4000);
  try{ f.fit(data); k=mix(mix(1,f.getMean()),f.getVariance()); }catch(...){k=0;} std::printf("%s,fit,s,4000,%016llx\n",n,(unsigned long long)k);
  k=mix(mix(mix(1,d.getMean()),d.getVariance()),d.getEntropy()); std::printf("%s,mom,s,1,%016llx\n",n,(unsigned long long)k);
}
int main(int c,char**){ dump=c>1;
 run("gaussian",GaussianDistribution(0,1),-9,9); run("gaussian2",GaussianDistribution(0.7,1.9),-15,16);
 run("lognormal",LogNormalDistribution(0.3,0.8),0.01,30); run("uniform",UniformDistribution(-1.3,2.7),-2,3);
 run("exponential",ExponentialDistribution(1.7),0,20); run("gamma",GammaDistribution(2.5,1.3),0,20); run("gammaL",GammaDistribution(150.5,1.3),60,180);
 run("beta",BetaDistribution(2.3,3.7),0,1); run("betaH",BetaDistribution(0.5,0.7),0,1); run("betaL",BetaDistribution(120.5,80.5),0.3,0.9);
 run("chisq",ChiSquaredDistribution(4.5),0,30); run("studentt",StudentTDistribution(5.5),-10,10); run("studenttL",StudentTDistribution(300),-6,6);
 run("cauchy",CauchyDistribution(0.4,1.7),-50,50); run("laplace",LaplaceDistribution(0.4,1.7),-20,20); run("logistic",LogisticDistribution(0.4,1.7),-30,30);
 run("gumbel",GumbelDistribution(0.4,1.7),-6,30); run("weibull",WeibullDistribution(1.7,2.3),0,15); run("pareto",ParetoDistribution(1.3,2.7),1,40);
 run("rayleigh",RayleighDistribution(1.7),0,12); run("halfnormal",HalfNormalDistribution(1.7),0,14); run("invgamma",InverseGammaDistribution(2.5,1.3),0.01,20);
 run("fisherf",FDistribution(5.5,8.5),0,12); run("erlang",ErlangDistribution(4,1.3),0,20); run("vonmises",VonMisesDistribution(0.4,3.7),-3.1,3.1); run("vonmisesL",VonMisesDistribution(0.4,120),-1,1.8);
 run("truncnormal",TruncatedNormalDistribution(0.4,1.7,-2,5),-3,6); run("poisson",PoissonDistribution(7.3),0,40,true); run("poissonL",PoissonDistribution(400.3),250,550,true);
 run("binomial",BinomialDistribution(40,0.37),0,41,true); run("negbinomial",NegativeBinomialDistribution(5.5,0.37),0,60,true); run("geometric",GeometricDistribution(0.37),0,40,true);
 run("bernoulli",BernoulliDistribution(0.37),0,2.99,true); run("discrete",DiscreteDistribution(-3,9),-5,12,true);
}
