// Prints one hash per (distribution, op, strategy, size): do two builds return the same bits?
// Inputs are fixed literals ranges, not quantiles, so both builds see the same doubles.
#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"
#include "libstats/platform/simd.h"
#include <bit>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>
using namespace stats;
using H = detail::PerformanceHint; using P = H::PreferredStrategy;
[[maybe_unused]] static std::uint64_t mix(std::uint64_t h, double v){ h^=std::bit_cast<std::uint64_t>(v); h*=1099511628211ull; return h^(h>>29); }
static bool dump=false;
#include <chrono>
#include <algorithm>
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template<class D> void run(const char* n, const D& d, double lo, double hi, bool integer=false){
  constexpr std::size_t N=8192; alignas(64) static double xb[N+64], rb[N+1088]; double* x=xb; double* r=rb+520;
  std::uint64_t s=88172645463325252ull;
  for(std::size_t i=0;i<N;++i){ s^=s<<13; s^=s>>7; s^=s<<17; double u=double(s>>11)*0x1p-53; x[i]=lo+(hi-lo)*u; if(integer) x[i]=double((long long)x[i]); }
  static double keep[N]; std::copy(x,x+N,keep); for(int e=0;e<2;++e){ if(e) for(std::size_t i=0;i<N;++i){ s^=s<<13; s^=s>>7; s^=s<<17; if((s>>20)%4==0) x[i]=((s>>30)&1)? lo-1-(hi-lo) : hi+1+(hi-lo); }
  for(int op=0;op<3;++op) for(int st=1;st<2;++st){
    std::size_t m= st?N:512; H h; h.strategy= st?P::FORCE_VECTORIZED:P::FORCE_SCALAR; std::span<const double> in(x,m); std::span<double> out(r,m);
    auto call=[&]{ if(op==0) d.getProbability(in,out,h); else if(op==1) d.getLogProbability(in,out,h); else d.getCumulativeProbability(in,out,h); };
    double t0=now(); while(now()-t0<0.004) call();
    double best=1e9; t0=now(); int k=0; while(now()-t0<0.012||k<5){ double a=now(); call(); best=std::min(best,now()-a); ++k; }
    std::printf("%s%s,%d,%s,%.4f\n",n,e?"/out":"",op,st?"V":"S",best/m*1e9);
  }}
}
static void k(const char*n,void(*f)(const double*,double*,std::size_t),double lo,double hi){ constexpr std::size_t N=1024; alignas(64) static double x[N],o[N+512]; for(std::size_t i=0;i<N;++i) x[i]=lo+(hi-lo)*double((i*7919)%N)/N; double b=1e9; for(int j=0;j<20000;++j){double a=now(); f(x,o,N); b=std::min(b,now()-a);} std::printf("k_%s,0,V,%.4f\n",n,b/N*1e9); }
int main(int c,char**){ dump=c>1; using VO=arch::simd::VectorOps;
 k("exp",[](const double*a,double*b,std::size_t n){VO::vector_exp(a,b,n);},-20,20); k("log",[](const double*a,double*b,std::size_t n){VO::vector_log(a,b,n);},0.01,50); k("log_neg",[](const double*a,double*b,std::size_t n){VO::vector_log(a,b,n);},-10,50); k("exp_over",[](const double*a,double*b,std::size_t n){VO::vector_exp(a,b,n);},-800,800);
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
