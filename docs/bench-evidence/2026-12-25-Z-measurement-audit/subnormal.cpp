// Cost of a batch whose results are normal, subnormal or zero; forced VECTORIZED, 256 values.
#include "libstats/distributions/gaussian.h"
#include "libstats/distributions/exponential.h"
#include "libstats/distributions/gamma.h"
#include "libstats/distributions/weibull.h"
#include "libstats/distributions/logistic.h"
#include "libstats/distributions/laplace.h"
#include <windows.h>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
#include <algorithm>
#include <cmath>
template<class D> void run(const char*nm,D d,double a,double b,const char*what){
  std::mt19937 g(42); std::uniform_real_distribution<double> u(a,b); std::vector<double>x(256),y(256); for(auto&v:x)v=u(g);
  double best=1e9; for(int k=0;k<20000;++k){auto t=std::chrono::steady_clock::now(); for(int j=0;j<8;++j)d.getProbability(std::span<const double>(x),std::span<double>(y)); best=std::min(best,std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-t).count()/2048);}
  int s=0,z=0; for(double v:y){s+=std::fpclassify(v)==FP_SUBNORMAL; z+=v==0;}
  std::printf("%-12s %-10s %.2f ns/elem  subnormal %d zero %d of 256\n",nm,what,best,s,z);
}
int main(){ PROCESS_POWER_THROTTLING_STATE s{1,1,0}; SetProcessInformation(GetCurrentProcess(),ProcessPowerThrottling,&s,sizeof s);
 using namespace stats;
 for(int r=0;r<2;++r){
 auto g=[]{return GaussianDistribution::create(0.0,1.0).unwrap();}; run("Gaussian",g(),1,6,"normal"); run("Gaussian",g(),37.7,38.4,"subnormal"); run("Gaussian",g(),40,45,"zero");
 auto e=[]{return ExponentialDistribution::create(1.0).unwrap();}; run("Exponential",e(),1,6,"normal"); run("Exponential",e(),709,744,"subnormal"); run("Exponential",e(),760,800,"zero");
 auto a=[]{return GammaDistribution::create(2.0,1.0).unwrap();}; run("Gamma",a(),1,6,"normal"); run("Gamma",a(),716,750,"subnormal"); run("Gamma",a(),770,800,"zero");
 auto l=[]{return LogisticDistribution::create(0.0,1.0).unwrap();}; run("Logistic",l(),1,6,"normal"); run("Logistic",l(),709,744,"subnormal"); run("Logistic",l(),760,800,"zero");
 auto p=[]{return LaplaceDistribution::create(0.0,1.0).unwrap();}; run("Laplace",p(),1,6,"normal"); run("Laplace",p(),709,744,"subnormal"); run("Laplace",p(),760,800,"zero");
 }}
